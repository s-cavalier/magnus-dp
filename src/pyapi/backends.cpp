#include "backends.hpp"
#include "dispatch.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>


std::unique_ptr<Magnus::KernelPlan> Magnus::make_plan(
    Params& p, size_t num_idx, size_t mat_idx, size_t int_idx, size_t gl_idx,
    bool vjp_record, Dispatch::KernelOp op
) {
    return GLBackends::dispatch(gl_idx, p, [&]<Dispatchable GLSpec>() -> std::unique_ptr<KernelPlan> {
        using GLIntegrator = typename GLSpec::type;
        return make_plan_with_gl(p, num_idx, mat_idx, int_idx, vjp_record, op, GLIntegrator{});
    });
}

std::unique_ptr<Magnus::KernelPlan> Magnus::make_vjp_plan(
    VJPParams& p, size_t num_idx, size_t mat_idx, size_t int_idx, size_t gl_idx,
    Dispatch::KernelOp op
) {
    return GLBackends::dispatch(gl_idx, p, [&]<Dispatchable GLSpec>() -> std::unique_ptr<KernelPlan> {
        using GLIntegrator = typename GLSpec::type;
        return make_vjp_plan_with_gl(p, num_idx, mat_idx, int_idx, op, GLIntegrator{});
    });
}
