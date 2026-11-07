#include "backends.hpp"
#include "dispatch.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>

extern "C" std::byte _binary_gl_nodes_bin_start[];

static std::once_flag default_gl_table_once;

void Magnus::initialize_default_gl_table() {
    std::call_once(default_gl_table_once, [] {
        try {
            (void)GLTable::get();
        } catch (const std::runtime_error&) {
            GLTable::update(std::make_shared<StaticTable>(_binary_gl_nodes_bin_start));
        }
    });
}

namespace {

template <class ParamsT, class Factory>
std::unique_ptr<Magnus::KernelPlan> dispatch_plan(
    ParamsT& p,
    size_t num_idx,
    size_t mat_idx,
    size_t int_idx,
    Factory&& factory
) {
    using namespace Magnus;

    initialize_default_gl_table();

    if ( p.n > 1 ) {
        size_t required_order = gl_max_n(p.n);
        if ( required_order > GLTable::get()->max_order() ) throw std::invalid_argument("requested magnus order exceeds GL table. Consider providing a larger table.");
    }

    return NumBackends::dispatch( num_idx, p, [&]<Dispatchable NumSpec>() -> std::unique_ptr<KernelPlan> {
        using NumT = typename NumSpec::type;

        return MatrixBackends::dispatch( mat_idx, p, [&]<Dispatchable MatSpec> () -> std::unique_ptr<KernelPlan> {
            using MatPolicy = typename MatSpec::template type<NumT>;
            static_assert(MatrixPolicy<MatPolicy>);

            return IntegratorBackends::dispatch( int_idx, p, [&]<Dispatchable IntSpec> () -> std::unique_ptr<KernelPlan> {
                using Int = typename IntSpec::template type<NumT, MatPolicy>;
                static_assert( Integrator<Int> );

                if ( (p.samples - 1) % Int::divisibility_requirement() != 0 ) throw std::invalid_argument("sample interval count violates integrator divisibility (a power of 2 is recommneded; i.e., total samples is 2^k + 1 for some k > 4)");

                return std::forward<Factory>(factory).template operator()<Int>();
            } );

        });

    });
}

}

std::unique_ptr<Magnus::KernelPlan> Magnus::make_plan(
    Params& p,
    size_t num_idx,
    size_t mat_idx,
    size_t int_idx,
    size_t gl_idx,
    bool vjp_record,
    Dispatch::KernelOp op
) {
    const size_t kernel_idx = static_cast<size_t>(op);
    if (!Dispatch::kernel_enabled(op)) {
        throw std::invalid_argument("kernel operation was not compiled into this build");
    }

    return dispatch_plan(p, num_idx, mat_idx, int_idx, [&]<Integrator Int>() -> std::unique_ptr<KernelPlan> {
        return GLBackends::dispatch(gl_idx, p, [&]<Dispatchable GLSpec>() -> std::unique_ptr<KernelPlan> {
            using GLIntegrator = typename GLSpec::type;

#if MAGNUS_ENABLE_VJP
            if (vjp_record) {
                if (kernel_idx >= kernels<Int, GLIntegrator, true>.size()) throw std::invalid_argument("invalid kernel operation");
                return std::make_unique<TypedKernelPlan<Int>>(
                    std::move(p), kernels<Int, GLIntegrator, true>[kernel_idx]
                );
            }
#else
            if (vjp_record) {
                throw std::invalid_argument("VJP support was not compiled into this build");
            }
#endif

            if (kernel_idx >= kernels<Int, GLIntegrator, false>.size()) throw std::invalid_argument("invalid kernel operation");
            return std::make_unique<TypedKernelPlan<Int>>(
                std::move(p), kernels<Int, GLIntegrator, false>[kernel_idx]
            );
        });
    });
}

std::unique_ptr<Magnus::KernelPlan> Magnus::make_vjp_plan(
    VJPParams& p,
    size_t num_idx,
    size_t mat_idx,
    size_t int_idx,
    size_t gl_idx,
    Dispatch::KernelOp op
) {
#if MAGNUS_ENABLE_VJP
    const size_t kernel_idx = static_cast<size_t>(op);
    if (!Dispatch::kernel_enabled(op)) {
        throw std::invalid_argument("kernel operation was not compiled into this build");
    }

    return dispatch_plan(p, num_idx, mat_idx, int_idx, [&]<Integrator Int>() -> std::unique_ptr<KernelPlan> {
        return GLBackends::dispatch(gl_idx, p, [&]<Dispatchable GLSpec>() -> std::unique_ptr<KernelPlan> {
            using GLIntegrator = typename GLSpec::type;

            if (kernel_idx >= vjp_kernels<Int, GLIntegrator>.size()) throw std::invalid_argument("invalid kernel operation");
            return std::make_unique<TypedVJPKernelPlan<Int>>(
                std::move(p),
                vjp_kernels<Int, GLIntegrator>[kernel_idx]
            );
        });
    });
#else
    (void)p;
    (void)num_idx;
    (void)mat_idx;
    (void)int_idx;
    (void)gl_idx;
    (void)op;
    throw std::invalid_argument("VJP support was not compiled into this build");
#endif
}
