// One contiguous interval per physical GPU. Keep both of q4e's tensor
// halves on that device and replace their cross-device reduction locally.
__global__ void sum_halves(float* out, const float* a, const float* b) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = a[i] + b[i];
}

struct Stage {
    Card halves[2];
    int first = 0, end = 0;
    bool needs_ple = false;
    cudaGraphExec_t graph[2][2]{};

    void capture(int T, bool sparse) {
        auto st = halves[0].st;
        Engine::s_T = T;
        Engine::s_long = sparse;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (!first) for (auto& h : halves) Engine::enqueue_wpart(h, 0);
        for (int p = 2*first+1; p <= 2*end; ++p) {
            for (auto& h : halves) Engine::enqueue_wpart(h, p);
            sum_halves<<<T*N/256,256,0,st>>>(halves[0].w_full, halves[0].w_part, halves[1].w_part);
            for (auto& h : halves)
                k_w_combine<<<dim3(D/256,T),256,0,st>>>(h.w_res, halves[0].w_full, h.w_li, h.w_sqp, h.d_T);
        }
        if (end == NL) for (auto& h : halves) Engine::enqueue_wpart(h, Engine::NPART-1);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&graph[sparse][T>1], g, graph_flags()));
        CK(cudaGraphDestroy(g));
    }
};

struct LayerPipeline : ServeEngine {
    static constexpr int chunk = 8;
    Engine host;
    std::vector<Stage> stages;
    std::vector<float> lg;
    float *res, *sq;
    explicit LayerPipeline(const std::string& path) : host(path), stages(requested_cards), lg(VOCAB) {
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
            if (i==NL-1) bytes += host.g.t("output.weight").nbytes;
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
                load_card(h, host.g, stage.first,stage.end);
                if (c) {
                    CK(cudaStreamDestroy(h.st));
                    h.st=stage.halves[0].st;
                }
                CK(cudaMalloc(&h.d_pos,4));
                for (auto& L : h.L) stage.needs_ple |= L.ple;
                for (auto& L : h.L) if (L.attn) {
                    L.Kc=halloc(size_t(MAXPOS)*HD);
                    L.Vc=halloc(size_t(MAXPOS)*HD);
                    if (L.idx_k.d) {
                        L.Kraw=hmapped(size_t(MAXPOS)*IDX_D);
                        L.Kpool=halloc(size_t(MAXPOS/4)*IDX_D);
                    }
                }
            }
            CK(cudaDeviceSynchronize());
            for (int T : {1,chunk}) {
                stage.capture(T,false);
                if (MAXPOS>QSA_LONG) stage.capture(T,true);
            }
            size_t free,all;
            CK(cudaMemGetInfo(&free,&all));
            std::fprintf(stderr,"q4e stage %d free %zu MiB\n",d,free>>20);
            if (free < (256ULL<<20)) throw std::runtime_error("less than 256 MiB stage reserve");
        }
        reset();
    }
    void reset() {
        host.hist.clear();
        for (auto& stage : stages) {
            CK(cudaSetDevice(stage.halves[0].dev));
            for (auto& h : stage.halves)
                host.each_state(h,[&](float* p,size_t,size_t n){ CK(cudaMemsetAsync(p,0,n*4,h.st)); });
        }
    }
    int run(const int* ids, int T, bool last) {
        int pos = host.hist.size();
        if (pos+T>MAXPOS) throw std::runtime_error("layer context exceeded");
        auto& input=stages.front().halves[0];
        for (int i=0;i<T;++i) {
            host.emb_row(ids[i],pos+i,input.h_wemb+i*N);
            host.ple_rows(ids[i],input.h_wple+i*N);
            host.hist.push_back(ids[i]);
        }
        for (auto& stage : stages) {
            auto& a=stage.halves[0];
            CK(cudaSetDevice(a.dev));
            auto st=a.st;
            for (auto& h : stage.halves) {
                CK(cudaMemcpyAsync(h.d_pos,&pos,4,cudaMemcpyHostToDevice,st));
                CK(cudaMemcpyAsync(h.d_T,&T,4,cudaMemcpyHostToDevice,st));
                if (!stage.first) {
                    CK(cudaMemcpyAsync(h.w_emb,input.h_wemb,T*N*4,cudaMemcpyHostToDevice,st));
                } else if (h.c) {
                    CK(cudaMemcpyAsync(h.w_res,a.w_res,T*D*4,cudaMemcpyDeviceToDevice,st));
                    CK(cudaMemcpyAsync(h.w_sqp,a.w_sqp,T*32*4,cudaMemcpyDeviceToDevice,st));
                } else {
                    CK(cudaMemcpyAsync(h.w_res,res,T*D*4,cudaMemcpyHostToDevice,st));
                    CK(cudaMemcpyAsync(h.w_sqp,sq,T*32*4,cudaMemcpyHostToDevice,st));
                }
                if (stage.needs_ple) CK(cudaMemcpyAsync(h.w_ple,input.h_wple,T*N*4,cudaMemcpyHostToDevice,st));
            }
            CK(cudaGraphLaunch(stage.graph[pos+T-1>=QSA_LONG][T>1],st));
            if (stage.end<NL) {
                CK(cudaMemcpyAsync(res,a.w_res,T*D*4,cudaMemcpyDeviceToHost,st));
                CK(cudaMemcpyAsync(sq,a.w_sqp,T*32*4,cudaMemcpyDeviceToHost,st));
            } else if (last) for (auto& h : stage.halves)
                CK(cudaMemcpyAsync(lg.data()+h.c*(VOCAB/2),h.w_logits+(T-1)*(VOCAB/2),VOCAB*2,cudaMemcpyDeviceToHost,st));
            CK(cudaStreamSynchronize(st));
        }
        return last ? int(std::max_element(lg.begin(),lg.end())-lg.begin()) : -1;
    }
    int vocab() const override { return VOCAB; }
    int max_context() const override { return MAXPOS; }
    bool is_eos(int t) const override { return t==248046 || t==248044; }
    int max_window() const override { return 1; }
    const std::vector<int>& tokens() const override { return host.hist; }
    int rewind(int p) override {
        if (p<int(host.hist.size())) reset();
        return host.hist.size();
    }
    int prefill(const int* ids,int n,const std::function<bool(int)>& done) override {
        int next=-1;
        for (int i=0;i<n;) {
            int T=n-i>=chunk ? chunk : 1;
            next=run(ids+i,T,i+T==n);
            i+=T;
            if (done && !done(i)) return -1;
        }
        return next;
    }
    void verify(const int* ids,int n,int* next) override {
        if (n!=1) throw std::runtime_error("layer split requires one token");
        *next=run(ids,1,true);
    }
    void commit(int a) override { if (a) throw std::runtime_error("unexpected draft"); }
    const float* logits(int) override { return lg.data(); }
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
        logits.write(reinterpret_cast<const char*>(pipeline.lg.data()),VOCAB*4);
        std::ofstream tokens(name+".tok");
        for (int j=0;j<greedy;++j) {
            tokens<<next<<'\n';
            if (j+1<greedy) next=pipeline.run(&next,1,true);
        }
        if (!tokens || !logits) throw std::runtime_error("dump failed");
    }
    return 0;
}
