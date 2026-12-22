// One contiguous interval per physical GPU. Keep both of q4e's tensor
// halves on that device and replace their cross-device reduction locally.
__global__ void sum_halves(float* out, const float* a, const float* b) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = a[i] + b[i];
}

// Exact-sized windows need no device-side length test. Keep the same
// reduction order as k_w_combine while avoiding a separate sum launch.
__global__ void combine_local(float* res,const float* a,const float* b,const float* li,float* sqp) {
    const int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x, j=t*N+i%N;
    const float r=res[t*D+i]+(a[j]+b[j])*2.f*sigm(li[t*(LR+HC)+LR+i/N]);
    res[t*D+i]=r;
    const float s=block_sum(r*r);
    if (!threadIdx.x) sqp[t*32+blockIdx.x]=s;
}

struct Stage {
    Card halves[2];
    int first = 0, end = 0;
    bool needs_ple = false;
    cudaGraphExec_t graph[2][TMAX+1]{}, mtp_graph[2]{};
    pf::Bufs b{};
    struct Transfer {
        cudaEvent_t ready{};
        float *res = nullptr, *sq = nullptr;
    };
    std::vector<Transfer> output;

    // Both halves use the same normalized input. Only half 0 updates
    // the shared residual and PLE history. GDN and attention stay split.
    void part(int p, int T, bool draft) {
        auto& a = halves[0];
        auto& z = halves[1];
        Engine::enqueue_wpart(a, p, draft ? &a.mtp : nullptr);
        Engine::enqueue_wpart(z, p, draft ? &z.mtp : nullptr, true);
        combine_local<<<dim3(D/256,T),256,0,a.st>>>(a.w_res,a.w_part,z.w_part,a.w_li,a.w_sqp);
    }
    void capture(int T, bool sparse, bool draft = false) {
        auto& a = halves[0];
        Engine::s_T = T;
        Engine::s_long = sparse;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(a.st, cudaStreamCaptureModeThreadLocal));
        if (draft) {
            Engine::mtp_input(a);
            part(1,1,true);
            part(2,1,true);
            CK(cudaMemcpyAsync(halves[1].w_res,a.w_res,D*4,cudaMemcpyDeviceToDevice,a.st));
            CK(cudaMemcpyAsync(halves[1].w_sqp,a.w_sqp,32*4,cudaMemcpyDeviceToDevice,a.st));
            for (auto& h : halves) Engine::mtp_head(h);
        } else {
            if (!first) Engine::enqueue_wpart(a,0);
            for (int p=2*first+1; p<=2*end; ++p) part(p,T,false);
            if (end == NL) {
                Engine::enqueue_wpart(a,Engine::NPART-1);
                Engine::enqueue_wpart(halves[1],Engine::NPART-1,nullptr,true);
            }
        }
        CK(cudaStreamEndCapture(a.st,&g));
        auto& executable = draft ? mtp_graph[sparse] : graph[sparse][T];
        CK(cudaGraphInstantiate(&executable,g,graph_flags()));
        CK(cudaGraphDestroy(g));
    }
    void read_layers(int T, int pos) {
        using C = pf::Chunk;
        auto st = b.st;
        for (int i=first; i<end; ++i) {
            const auto& L = halves[0].L[i];
            if (L.ple) C::ple(b,L,T);
            C::hc(b,L.hca_norm,L.hca_di,L.hca_up,T,i>first && !L.ple);
            for (int pass=0; pass<2; ++pass) {
                if (pass) C::hc(b,L.hcf_norm,L.hcf_di,L.hcf_up,T,true);
                for (auto& h : halves) {
                    const auto& layer = h.L[i];
                    if (!pass) {
                        if (layer.attn) C::attn(b,layer,T,pos);
                        else C::gdn(b,layer,T);
                    } else if (layer.gu_type == T_Q8_0 && layer.d_type == T_Q8_0) {
                        C::route(b,layer,T);
                        layer_q8_gu<<<dim3(TOPK*FFH/8,T),256,0,st>>>(layer.gate_e,layer.up_e,b.sel,b.mixed,b.ye);
                        layer_q8_down<<<dim3(N/8,T),256,0,st>>>(layer.down_e,b.sel,b.wsel,b.ye,b.part);
                        C::shared(b,layer,T);
                        sum_halves<<<T*N/256,256,0,st>>>(b.part,b.part,b.ysh);
                    } else C::moe(b,layer,T);
                    std::swap(b.part,b.recv);
                }
                sum_halves<<<T*N/256,256,0,st>>>(b.full,b.part,b.recv);
                if (!pass || (i+1<end && !halves[0].L[i+1].ple)) {
                    const float* norm=pass ? halves[0].L[i+1].hca_norm : L.hcf_norm;
                    pf::k_pf_cxn<<<dim3(HC,T),256,0,st>>>(b.res,b.full,b.li,b.sqp,norm,b.xn,b.rs,EPS);
                } else k_w_combine<<<dim3(D/256,T),256,0,st>>>(b.res,b.full,b.li,b.sqp,b.dT);
            }
        }
    }
};

struct LayerPipeline : ServeEngine {
    static constexpr int chunk = 8;
    Engine host;
    std::vector<Stage> stages;
    std::vector<float> lg;
    float *res, *sq;
    bool mtp;
    float* saved = nullptr;
    int block = 1024, pending = 0, last_rows = 0;
    struct Input { float *emb, *ple; };
    std::vector<Input> inputs;
    explicit LayerPipeline(const std::string& path, bool draft=false, std::string vocab_path={})
        : host(path), stages(requested_cards), lg(VOCAB), mtp(draft) {
        if (const char* e=std::getenv("Q4E_LAYER_CHUNK"))
            block = std::clamp(std::atoi(e),128,4096);
        if (const char* e=std::getenv("Q4E_PF"); e && std::string(e)=="0") block=0;
        size_t free_min=SIZE_MAX;
        // Prefix sums include both K/V heads, pooled keys and the output
        // projection. Partition by free VRAM, rounding only at layer edges.
        size_t prefix[NL+1]{}, capacity[6]{}, total = 0;
        constexpr size_t reserve = 512ULL << 20;
        for (int i=0; i<NL; ++i) {
            auto key = blk(i, "");
            size_t bytes = 0;
            for (const auto& t : host.g.tensors())
                if (t.first.compare(0,key.size(),key)==0) bytes += t.second.nbytes;
            if (i%4==3) bytes += size_t(MAXPOS)*(8*HD+IDX_D);
            if (i==NL-1) {
                bytes += host.g.t("output.weight").nbytes;
                if (mtp) {
                    bytes += size_t(MAXPOS)*(8*HD+IDX_D) + (128ULL<<20);
                    for (auto& t : host.g.tensors())
                        if (t.first.find(blk(NL,""))==0) bytes+=t.second.nbytes;
                }
            }
            prefix[i+1] = prefix[i]+bytes;
        }
        for (int d=0; d<requested_cards; ++d) {
            CK(cudaSetDevice(d));
            size_t free, all;
            CK(cudaMemGetInfo(&free,&all));
            if (free <= reserve) throw std::runtime_error("insufficient free VRAM");
            total += capacity[d] = free-reserve;
        }
        CK(cudaMallocHost(&res, chunk*D*4));
        CK(cudaMallocHost(&sq, chunk*32*4));
        size_t cumulative = 0;
        for (int d=0; d<requested_cards; ++d) {
            auto& stage = stages[d];
            stage.first = d ? stages[d-1].end : 0;
            cumulative += capacity[d];
            double target = double(prefix[NL])*cumulative/total;
            stage.end = stage.first+1;
            while (stage.end < NL-(requested_cards-d-1) &&
                   (prefix[stage.end]+prefix[stage.end+1])*0.5 < target) ++stage.end;
            std::fprintf(stderr,"q4e stage %d layers [%d,%d)\n",d,stage.first,stage.end);
            CK(cudaSetDevice(d));
            for (int c=0; c<2; ++c) {
                auto& h = stage.halves[c];
                h.dev=d;
                h.c=c;
                load_card(h, host.g, stage.first,stage.end,mtp && stage.end==NL);
                if (c) {
                    CK(cudaStreamDestroy(h.st));
                    h.st=stage.halves[0].st;
                    CK(cudaFree(h.w_mixed));
                    h.w_mixed=stage.halves[0].w_mixed;
                }
                CK(cudaMalloc(&h.d_pos,4));
                CK(cudaHostAlloc(&h.h_pos,4,cudaHostAllocDefault));
                for (auto& L : h.L) stage.needs_ple |= L.ple;
                for (auto* ptr : Engine::layers_with_attn(h)) {
                    auto& L=*ptr;
                    L.Kc=halloc(size_t(MAXPOS)*HD);
                    L.Vc=halloc(size_t(MAXPOS)*HD);
                    if (L.idx_k.d) {
                        L.Kraw=hmapped(size_t(MAXPOS)*IDX_D);
                        L.Kpool=halloc(size_t(MAXPOS/4)*IDX_D);
                    }
                }
            }
            if (mtp && stage.end==NL) {
                saved=dalloc(chunk*D);
                host.load_drafter(vocab_path.empty()?default_draft_vocab():vocab_path,stage.halves);
                stage.capture(1,false,true);
                if (MAXPOS>QSA_LONG) stage.capture(1,true,true);
            }
            CK(cudaDeviceSynchronize());
            for (int T : {1,chunk}) {
                stage.capture(T,false);
                if (MAXPOS>QSA_LONG) stage.capture(T,true);
            }
            size_t free,all;
            CK(cudaMemGetInfo(&free,&all));
            std::fprintf(stderr,"q4e stage %d free %zu MiB\n",d,free>>20);
            free_min=std::min(free_min,free);
            if (free < (256ULL<<20)) throw std::runtime_error("less than 256 MiB stage reserve");
        }
        while (block && pf::Bufs::bytes(block,mtp)+(320ULL<<20)>free_min)
            block = block>128 ? block/2 : 0;
        std::fprintf(stderr,"q4e layer prefill block %d, MTP %d\n",block,int(mtp));
        if (block) {
            inputs.resize(stages.size());
            for (auto& x : inputs) {
                CK(cudaMallocHost(&x.emb,(block+1)*N*4));
                CK(cudaMallocHost(&x.ple,block*N*4));
            }
            for (auto& s : stages) {
                CK(cudaSetDevice(s.halves[0].dev));
                s.b.alloc(block,s.halves[0].st,mtp && s.end==NL);
                s.output.resize(inputs.size());
                // Bufs::set_chunk uses eight pinned integers per in-flight block.
                if (inputs.size()>2) {
                    CK(cudaFreeHost(s.b.hi));
                    CK(cudaHostAlloc(&s.b.hi,inputs.size()*8*sizeof(int),cudaHostAllocPortable));
                }
                for (auto& out : s.output) {
                    CK(cudaEventCreateWithFlags(&out.ready,cudaEventDisableTiming));
                    if (s.end<NL) {
                        CK(cudaMallocHost(&out.res,block*D*4));
                        CK(cudaMallocHost(&out.sq,block*32*4));
                    }
                }
            }
        }
        reset();
    }
    void reset() {
        host.hist.clear();
        pending=last_rows=0;
        for (auto& s : stages) {
            CK(cudaSetDevice(s.halves[0].dev));
            for (auto& h : s.halves) {
                host.each_state(h,[&](float* p,size_t,size_t n){ CK(cudaMemsetAsync(p,0,n*4,h.st)); });
                if (h.mtp.attn) {
                    CK(cudaMemsetAsync(h.mtp.Kc,0,HD*2,h.st));
                    CK(cudaMemsetAsync(h.mtp.Vc,0,HD*2,h.st));
                }
            }
        }
    }

    // One pinned slot per in-flight block at each boundary. The last stage's completion event
    // releases the entire slot, including all earlier stages' host inputs.
    void bulk(const int* ids,int T,int slot) {
        const int pos=host.hist.size();
        auto& x=inputs[slot];
        for (int i=0;i<T;++i) {
            host.emb_row(ids[i],pos+i,x.emb+i*N);
            host.ple_rows(ids[i],x.ple+i*N);
            host.hist.push_back(ids[i]);
        }
        if (mtp) host.emb_row(ids[T],pos+T,x.emb+T*N);
        Stage::Transfer* prev=nullptr;
        for (auto& s : stages) {
            CK(cudaSetDevice(s.halves[0].dev));
            auto& b=s.b;
            auto& out=s.output[slot];
            b.set_chunk(T,pos,slot);
            auto copy=[&](float* dst,const float* src,int width) {
                CK(cudaMemcpyAsync(dst,src,T*width*4,cudaMemcpyHostToDevice,b.st));
            };
            if (s.needs_ple) copy(b.pemb,x.ple,N);
            if (mtp && s.end==NL) copy(b.memb,x.emb+N,N);
            if (prev) {
                CK(cudaStreamWaitEvent(b.st,prev->ready,0));
                copy(b.res,prev->res,D);
                copy(b.sqp,prev->sq,32);
            } else {
                copy(b.emb,x.emb,N);
                k_w_init<<<dim3(D/256,T),256,0,b.st>>>(b.emb,b.res,b.sqp,b.dT);
            }
            s.read_layers(T,pos);
            if (s.end<NL) {
                CK(cudaMemcpyAsync(out.res,b.res,T*D*4,cudaMemcpyDeviceToHost,b.st));
                CK(cudaMemcpyAsync(out.sq,b.sqp,T*32*4,cudaMemcpyDeviceToHost,b.st));
            } else if (mtp) {
                for (auto& h : s.halves) pf::Chunk::mtp_kv(b,h,T);
            }
            CK(cudaEventRecord(out.ready,b.st));
            prev=&out;
        }
    }
    // Catch up all committed rows before predicting the next token.
    // Rejected rows are overwritten at their original KV positions.
    int predict(int tok,int pos,const float* residual) {
        auto& s=stages.back();
        auto& a=s.halves[0];
        CK(cudaSetDevice(a.dev));
        host.emb_row(tok,pos,a.h_me);
        CK(cudaMemcpyAsync(a.m_e,a.h_me,N*4,cudaMemcpyHostToDevice,a.st));
        CK(cudaMemcpyAsync(a.m_h,residual,D*4,cudaMemcpyDeviceToDevice,a.st));
        for (auto& h : s.halves) {
            *h.h_pos=pos;
            *h.h_wT=1;
            CK(cudaMemcpyAsync(h.d_pos,h.h_pos,4,cudaMemcpyHostToDevice,a.st));
            CK(cudaMemcpyAsync(h.d_T,h.h_wT,4,cudaMemcpyHostToDevice,a.st));
        }
        CK(cudaGraphLaunch(s.mtp_graph[pos>=QSA_LONG],a.st));
        for (auto& h : s.halves)
            CK(cudaMemcpyAsync(h.h_mam,h.m_am,12,cudaMemcpyDeviceToHost,a.st));
        CK(cudaStreamSynchronize(a.st));
        auto& best=s.halves[s.halves[1].h_mam[0]>a.h_mam[0]];
        int id;
        std::memcpy(&id,best.h_mam+1,4);
        return best.dids.at(id);
    }
    int catch_up(int last) {
        int n=host.hist.size(), result=-1;
        for (int i=0;i<pending;++i) {
            int pos=n-pending+i+1;
            result=predict(pos==n ? last : host.hist[pos],pos,saved+i*D);
        }
        pending=0;
        return result;
    }
    int draft(int last,int k,int* out) override {
        if (!mtp || !pending || k<1) return 0;
        out[0]=catch_up(last);
        if (k==1) return 1;
        out[1]=predict(out[0],int(host.hist.size())+1,stages.back().halves[0].m_out);
        return 2;
    }
    int run(const int* ids,int T,bool snap,int* next=nullptr) {
        int pos=host.hist.size();
        if (T<1 || T>chunk || pos+T>MAXPOS) throw std::runtime_error("layer window outside context");
        if (mtp && pending) catch_up(ids[0]);
        auto& input=stages.front().halves[0];
        for (int i=0;i<T;++i) {
            host.emb_row(ids[i],pos+i,input.h_wemb+i*N);
            host.ple_rows(ids[i],input.h_wple+i*N);
            host.hist.push_back(ids[i]);
        }
        for (auto& s : stages) {
            auto& a=s.halves[0];
            CK(cudaSetDevice(a.dev));
            auto st=a.st;
            bool sparse=pos+T-1>=QSA_LONG;
            if (!s.graph[sparse][T]) s.capture(T,sparse);
            for (auto& h : s.halves) {
                *h.h_pos=pos;
                *h.h_wT=T;
                *h.h_snap=snap;
                CK(cudaMemcpyAsync(h.d_pos,h.h_pos,4,cudaMemcpyHostToDevice,st));
                CK(cudaMemcpyAsync(h.d_T,h.h_wT,4,cudaMemcpyHostToDevice,st));
                CK(cudaMemcpyAsync(h.d_snap,h.h_snap,4,cudaMemcpyHostToDevice,st));
            }
            if (!s.first) CK(cudaMemcpyAsync(a.w_emb,input.h_wemb,T*N*4,cudaMemcpyHostToDevice,st));
            else {
                CK(cudaMemcpyAsync(a.w_res,res,T*D*4,cudaMemcpyHostToDevice,st));
                CK(cudaMemcpyAsync(a.w_sqp,sq,T*32*4,cudaMemcpyHostToDevice,st));
            }
            if (s.needs_ple) CK(cudaMemcpyAsync(a.w_ple,input.h_wple,T*N*4,cudaMemcpyHostToDevice,st));
            CK(cudaGraphLaunch(s.graph[sparse][T],st));
            if (s.end<NL) {
                CK(cudaMemcpyAsync(res,a.w_res,T*D*4,cudaMemcpyDeviceToHost,st));
                CK(cudaMemcpyAsync(sq,a.w_sqp,T*32*4,cudaMemcpyDeviceToHost,st));
            } else {
                if (mtp) CK(cudaMemcpyAsync(saved,a.w_res,T*D*4,cudaMemcpyDeviceToDevice,st));
                for (auto& h : s.halves)
                    CK(cudaMemcpyAsync(h.h_wam,h.w_am,T*8,cudaMemcpyDeviceToHost,st));
            }
            CK(cudaStreamSynchronize(st));
        }
        auto& halves=stages.back().halves;
        int id=0;
        for (int i=0;i<T;++i) {
            int side=halves[1].h_wam[2*i]>halves[0].h_wam[2*i];
            std::memcpy(&id,halves[side].h_wam+2*i+1,4);
            if (next) next[i]=id;
        }
        last_rows=T;
        pending=mtp ? T : 0;
        return id;
    }
    int vocab() const override { return VOCAB; }
    int max_context() const override { return MAXPOS; }
    bool is_eos(int t) const override { return t==248046 || t==248044; }
    int max_window() const override { return chunk; }
    const std::vector<int>& tokens() const override { return host.hist; }
    int rewind(int p) override {
        if (p<int(host.hist.size())) reset();
        return host.hist.size();
    }
    int prefill(const int* ids,int n,const std::function<bool(int)>& done) override {
        if (n<1 || host.hist.size()+n>size_t(MAXPOS)) throw std::runtime_error("invalid prompt length");
        if (mtp && pending) catch_up(ids[0]);
        if (block && n>32) {
            const int depth=int(inputs.size());
            auto& last=stages.back();
            int i=0, seq=0;
            while (i<n-1) {
                int slot=seq%depth;
                if (seq>=depth) {
                    CK(cudaEventSynchronize(last.output[slot].ready));
                    if (done && !done((seq-depth+1)*block)) {
                        CK(cudaEventSynchronize(last.output[(seq-1)%depth].ready));
                        return -1;
                    }
                }
                int T=std::min(block,n-1-i);
                bulk(ids+i,T,slot);
                i+=T;
                ++seq;
            }
            CK(cudaEventSynchronize(last.output[(seq-1)%depth].ready));
            if (done && !done(i)) return -1;
            return run(ids+i,1,false);
        }
        int next=-1;
        for (int i=0;i<n;) {
            // The serving protocol samples logits(0) after prefill.
            // End the read with a one-row window, including for short prompts.
            int T=i==n-1 ? 1 : std::min(chunk,n-1-i);
            next=run(ids+i,T,false);
            i+=T;
            if (done && !done(i)) return -1;
        }
        return next;
    }
    void verify(const int* ids,int n,int* next) override { run(ids,n,n>1,next); }
    void commit(int a) override {
        if (a<0 || a>=last_rows) throw std::runtime_error("invalid accepted draft count");
        if (a+1==last_rows) return;
        host.hist.resize(host.hist.size()-last_rows+a+1);
        pending=mtp ? a+1 : 0;
        for (auto& s : stages) {
            CK(cudaSetDevice(s.halves[0].dev));
            for (auto& h : s.halves)
                if (h.n_ctab) k_commit<<<dim3(32,h.n_ctab),256,0,h.st>>>(h.d_ctab,a);
        }
    }
    const float* logits(int r) override {
        if (r<0 || r>=last_rows) throw std::runtime_error("invalid logit row");
        auto& s=stages.back();
        CK(cudaSetDevice(s.halves[0].dev));
        for (auto& h : s.halves)
            CK(cudaMemcpy(lg.data()+h.c*(VOCAB/2),h.w_logits+r*(VOCAB/2),VOCAB*2,cudaMemcpyDeviceToHost));
        return lg.data();
    }
};

int pipeline_dump(const std::string& model,const std::string& prompts,const std::string& dump,int greedy) {
    LayerPipeline pipeline(model);
    int n=0;
    for (auto& ids : read_prompts(prompts)) {
        pipeline.reset();
        if (ids.empty()) throw std::runtime_error("empty prompt");
        int next=pipeline.prefill(ids.data(),ids.size(),{});
        auto name=dump+"."+std::to_string(n++);
        std::ofstream logits(name,std::ios::binary);
        logits.write(reinterpret_cast<const char*>(pipeline.logits(pipeline.last_rows-1)),VOCAB*4);
        std::ofstream tokens(name+".tok");
        for (int j=0;j<greedy;++j) {
            tokens<<next<<'\n';
            if (j+1<greedy) next=pipeline.run(&next,1,false);
        }
        if (!tokens || !logits) throw std::runtime_error("dump failed");
    }
    return 0;
}
