#ifndef __GAUSS_LEGENDRE_BACKENDS_HPP__
#define __GAUSS_LEGENDRE_BACKENDS_HPP__

#include "dispatch.hpp"
#include "gausslegendre.hpp"

namespace Magnus {

    namespace detail {

        inline bool enough_parallel_gl_work(size_t n, size_t samples) {
            if (n <= 1) return false;

            constexpr size_t min_parallel_work = 30'000;
            const size_t gl_order = gl_max_n(n);
            const size_t work_per_sample = (n - 1) * gl_order;
            const size_t min_samples = (min_parallel_work + work_per_sample - 1) / work_per_sample;
            return samples >= min_samples;
        }

        inline bool enough_parallel_gl_work(const ParamsBase& p) {
            return enough_parallel_gl_work(p.n, p.samples);
        }

    }


    struct GLForLoopBackend {
        using type = GL_forloop;

        static constexpr std::string_view dispatch_name() { return "serial"; }
        static bool valid([[maybe_unused]] const ParamsBase&) { return true; }
        static bool use([[maybe_unused]] const ParamsBase&) { return true; }
    };

    struct GLOpenMPBackend {
        using type = GL_openmp;

        static constexpr std::string_view dispatch_name() { return "openmp"; }
        static bool valid([[maybe_unused]] const ParamsBase&) { return true; }

        static bool use(const ParamsBase& p) {
            return valid(p) && detail::enough_parallel_gl_work(p);
        }
    };

    using GLBackends = type_list<MAGNUS_GL_BACKEND_TYPES>;

}

#endif
