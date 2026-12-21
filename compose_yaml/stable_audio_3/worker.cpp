// SparkTalk SA3 worker. Keep the CUDA pipeline resident between requests.
// Dedicated binary response pipe keeps upstream diagnostics out of WAV bytes.
#include "sa3_pipeline.h"
#include "wav.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <cmath>

int main() {
    FILE *out = fdopen(std::stoi(std::getenv("SFX_REPLY_FD")), "wb");
    if (!out) return 1;
    try {
        sa3::ModelPaths paths;
        std::string error;
        if (!sa3::ModelPaths::resolve("/models","medium","f16","f16","f16",paths,error))
            throw std::runtime_error(error);
        sa3::Pipeline pipeline;
        pipeline.load(paths, 6);
        unsigned seed, length, samples;
        while (std::scanf("%u %u %u", &seed, &samples, &length) == 3) {
            if (std::getchar()!='\n' || !length || length>4100 || samples<4410 || samples>5292000)
                return 2;
            sa3::GenParams params;
            params.prompt.resize(length);
            if (std::fread(params.prompt.data(),1,length,stdin)!=length) return 2;
            params.frames=(samples+4095)/4096;
            params.target_n_samp=samples;
            params.seed=seed;
            params.steps=8;
            params.rng="torch-cuda";
            params.keep_models=true;
            params.on_progress=[&](const sa3::Progress& tick) {
                std::fprintf(out,"%s %d %d\n",tick.stage,tick.step,tick.total);
                std::fflush(out);
            };
            auto r=pipeline.generate(params);
            if (r.n_ch!=2 || r.sample_rate!=44100 || r.n_samp!=int(samples))
                throw std::runtime_error("unexpected audio dimensions");
            auto wav=sa3::wav_planar_bytes(r.samples.data(),r.n_samp,r.n_ch,r.sample_rate);
            std::fprintf(out,"wav %zu\n",wav.size());
            if (std::fwrite(wav.data(),1,wav.size(),out)!=wav.size()) return 3;
            std::fflush(out);
        }
    } catch(const std::exception &e) {
        std::fprintf(stderr,"SA3 error: %s\n",e.what());
        return 1;
    }
}
