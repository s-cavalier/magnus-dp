#include "backends.hpp"

#include <algorithm>
#include <exception>
#include <functional>
#include <latch>
#include <optional>
#include <string_view>
#include <type_traits>

#include <pybind11/pybind11.h>

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace py = pybind11;
namespace ffi = xla::ffi;

namespace Magnus::JaxFfi {

namespace {

class XlaGLThreadPool {
    ffi::ThreadPool& pool;
    size_t threads;

public:
    explicit XlaGLThreadPool(ffi::ThreadPool& pool) :
        pool(pool),
        threads(static_cast<size_t>(std::max<int64_t>(1, pool.num_threads()))) {}

    size_t thread_count() const {
        return threads;
    }

    void schedule(std::move_only_function<void() noexcept> fn) noexcept {
        pool.Schedule([fn = std::move(fn)]() mutable noexcept {
            std::invoke(fn);
        });
    }

    size_t lane_count(size_t order) const {
        return std::min(order, threads);
    }

    void invoke(size_t order, GLNoThrowInvocable auto&& fn) {
        const size_t lanes = lane_count(order);
        std::latch done(lanes - 1);

        auto run_lane = [&](size_t lane) noexcept {
            const size_t begin = order * lane / lanes;
            const size_t end = order * (lane + 1) / lanes;
            for (size_t q = begin; q < end; ++q) std::invoke(fn, q, static_cast<int>(lane));
        };

        for (size_t lane = 1; lane < lanes; ++lane) {
            schedule([&, lane] noexcept {
                run_lane(lane);
                done.count_down();
            });
        }
        run_lane(0);
        done.wait();
    }
};

bool use_xla_pool(std::string_view backend, size_t n, size_t samples) {
    if (backend == "threadpool") return true;
    return backend == "Auto" && detail::enough_parallel_gl_work(n, samples);
}

struct JaxMatrixLayout {
    static size_t backend(std::string_view name) { return MatrixBackends::resolve(name); }

    template <Numeric NumT, class ParamsT, class Factory>
    static void run(ParamsT params, Dispatch::KernelOp, Factory&& factory) {
        detail::run_raw<NumT>(std::move(params), std::forward<Factory>(factory));
    }
};

struct JaxSpaceCurveLayout {
    static size_t backend(std::string_view) { return MatrixBackends::resolve("SpaceCurve"); }

    template <Numeric NumT, class ParamsT, class Factory>
    static void run(ParamsT params, Dispatch::KernelOp op, Factory&& factory) {
        detail::run_spacecurve_raw<NumT>(std::move(params), op, std::forward<Factory>(factory));
    }
};

template <Numeric NumT, class Layout>
ffi::Error run_forward_typed(
    size_t n, std::string_view op, double t0, double tf,
    std::string_view matrix_backend, std::string_view integrator,
    std::string_view gl_backend, size_t samples, size_t dim,
    ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out,
    NumT* carry, XlaGLThreadPool& pool
) {
    const auto op_idx = Dispatch::op_from_str(op);
    const size_t mat_idx = Layout::backend(matrix_backend);
    const size_t int_idx = IntegratorBackends::resolve(integrator);
    const bool record_vjp = carry != nullptr;
    Params params{DefaultData<NumT>{data.typed_data<NumT>(), out->typed_data<NumT>(), carry}, n, dim, samples, t0, tf};

    if (use_xla_pool(gl_backend, n, samples)) {
        auto factory = [&](Params& p, size_t num_idx) {
            return make_plan_with_gl(p, num_idx, mat_idx, int_idx, record_vjp, op_idx, pool);
        };
        Layout::template run<NumT>(std::move(params), op_idx, factory);
    } else {
        detail::ForwardPlanFactory factory{mat_idx, int_idx, GLBackends::resolve(gl_backend), record_vjp, op_idx};
        Layout::template run<NumT>(std::move(params), op_idx, factory);
    }
    return ffi::Error::Success();
}

template <Numeric NumT, class Layout>
ffi::Error run_vjp_typed(
    size_t n, std::string_view op, double t0, double tf,
    std::string_view matrix_backend, std::string_view integrator,
    std::string_view gl_backend, size_t samples, size_t dim,
    ffi::AnyBuffer data, ffi::AnyBuffer cotangent,
    std::optional<ffi::AnyBuffer> carry, ffi::Result<ffi::AnyBuffer> out,
    XlaGLThreadPool& pool
) {
    const auto op_idx = Dispatch::op_from_str(op);
    const size_t mat_idx = Layout::backend(matrix_backend);
    const size_t int_idx = IntegratorBackends::resolve(integrator);
    VJPParams params{
        VJPData<NumT>{data.typed_data<NumT>(), cotangent.typed_data<NumT>(), out->typed_data<NumT>(), carry ? carry->typed_data<NumT>() : nullptr},
        n, dim, samples, t0, tf
    };

    if (use_xla_pool(gl_backend, n, samples)) {
        auto factory = [&](VJPParams& p, size_t num_idx) {
            return make_vjp_plan_with_gl(p, num_idx, mat_idx, int_idx, op_idx, pool);
        };
        Layout::template run<NumT>(std::move(params), op_idx, factory);
    } else {
        detail::VJPPlanFactory factory{mat_idx, int_idx, GLBackends::resolve(gl_backend), op_idx};
        Layout::template run<NumT>(std::move(params), op_idx, factory);
    }
    return ffi::Error::Success();
}

template <Numeric NumT>
ffi::Error matrix_impl(size_t n, std::string_view op, double t0, double tf,
    std::string_view matrix_backend, std::string_view integrator, std::string_view gl_backend,
    size_t samples, size_t dim, ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out, XlaGLThreadPool& pool) {
    return run_forward_typed<NumT, JaxMatrixLayout>(n, op, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, out, nullptr, pool);
}

template <Numeric NumT>
ffi::Error matrix_impl_fwd(size_t n, std::string_view op, double t0, double tf,
    std::string_view matrix_backend, std::string_view integrator, std::string_view gl_backend,
    size_t samples, size_t dim, ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out,
    ffi::Result<ffi::AnyBuffer> carry_out, XlaGLThreadPool& pool) {
    return run_forward_typed<NumT, JaxMatrixLayout>(n, op, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, out, carry_out->typed_data<NumT>(), pool);
}

template <Numeric NumT>
ffi::Error spacecurve_impl(size_t n, std::string_view op, double t0, double tf,
    std::string_view integrator, std::string_view gl_backend, size_t samples,
    ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out, XlaGLThreadPool& pool) {
    return run_forward_typed<NumT, JaxSpaceCurveLayout>(n, op, t0, tf, "SpaceCurve", integrator, gl_backend, samples, 2, data, out, nullptr, pool);
}

template <Numeric NumT>
ffi::Error spacecurve_impl_fwd(size_t n, std::string_view op, double t0, double tf,
    std::string_view integrator, std::string_view gl_backend, size_t samples,
    ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out,
    ffi::Result<ffi::AnyBuffer> carry_out, XlaGLThreadPool& pool) {
    return run_forward_typed<NumT, JaxSpaceCurveLayout>(n, op, t0, tf, "SpaceCurve", integrator, gl_backend, samples, 2, data, out, carry_out->typed_data<NumT>(), pool);
}

template <Numeric NumT>
ffi::Error matrix_impl_bwd(size_t n, std::string_view op, double t0, double tf,
    std::string_view matrix_backend, std::string_view integrator, std::string_view gl_backend,
    size_t samples, size_t dim, ffi::AnyBuffer data, ffi::AnyBuffer cotangent,
    std::optional<ffi::AnyBuffer> carry, ffi::Result<ffi::AnyBuffer> out, XlaGLThreadPool& pool) {
    return run_vjp_typed<NumT, JaxMatrixLayout>(n, op, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, cotangent, carry, out, pool);
}

template <Numeric NumT>
ffi::Error spacecurve_impl_bwd(size_t n, std::string_view op, double t0, double tf,
    std::string_view integrator, std::string_view gl_backend, size_t samples,
    ffi::AnyBuffer data, ffi::AnyBuffer cotangent, std::optional<ffi::AnyBuffer> carry,
    ffi::Result<ffi::AnyBuffer> out, XlaGLThreadPool& pool) {
    return run_vjp_typed<NumT, JaxSpaceCurveLayout>(n, op, t0, tf, "SpaceCurve", integrator, gl_backend, samples, 2, data, cotangent, carry, out, pool);
}

enum class JaxCall { Forward, ForwardCarry, VJP };

template <bool SpaceCurve, JaxCall Call, class Fn>
ffi::Error checked_dispatch(
    size_t n, std::string_view op, ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data, ffi::Result<ffi::AnyBuffer> out,
    std::optional<ffi::AnyBuffer> cotangent,
    std::optional<ffi::AnyBuffer> carry,
    ffi::Result<ffi::AnyBuffer>* carry_out,
    std::string_view unknown_error, Fn&& fn
) {
    XlaGLThreadPool pool(thread_pool);
    try {
        if (data.element_type() != out->element_type()) return ffi::Error::InvalidArgument("input and output dtypes must match");
        if constexpr (Call == JaxCall::VJP) {
            if (data.element_type() != cotangent->element_type()) return ffi::Error::InvalidArgument("input and cotangent dtypes must match");
        } else if constexpr (Call == JaxCall::ForwardCarry) {
            if (data.element_type() != (*carry_out)->element_type()) return ffi::Error::InvalidArgument("input and carry dtypes must match");
        }

        size_t samples, dim;
        if constexpr (SpaceCurve) {
            auto shape = detail::spacecurve_input_shape(n, data.dimensions());
            samples = shape.samples;
            dim = 2;
        } else {
            auto shape = detail::matrix_input_shape(n, data.dimensions());
            samples = shape.samples;
            dim = shape.dim;
        }

        if constexpr (Call == JaxCall::VJP) {
            if constexpr (SpaceCurve) {
                detail::validate_spacecurve_output_shape(op, n, cotangent->dimensions());
                detail::validate_shape(out->dimensions(), {samples, size_t{3}}, "SpaceCurve VJP output must match the input shape");
            } else {
                detail::validate_matrix_output_shape(op, n, dim, cotangent->dimensions());
                detail::validate_shape(out->dimensions(), {samples, dim, dim}, "matrix VJP output must match the input shape");
            }
            if (carry) {
                if (data.element_type() != carry->element_type()) return ffi::Error::InvalidArgument("input and carry dtypes must match");
                detail::validate_vjp_data_shape(n, samples, dim, carry->dimensions());
            }
        } else {
            if constexpr (SpaceCurve) detail::validate_spacecurve_output_shape(op, n, out->dimensions());
            else detail::validate_matrix_output_shape(op, n, dim, out->dimensions());
            if constexpr (Call == JaxCall::ForwardCarry)
                detail::validate_vjp_data_shape(n, samples, dim, (*carry_out)->dimensions());
        }

        switch (data.element_type()) {
            case ffi::F32: return fn.template operator()<f32>(samples, dim, pool);
            case ffi::F64: return fn.template operator()<f64>(samples, dim, pool);
            case ffi::C64: return fn.template operator()<c32>(samples, dim, pool);
            case ffi::C128: return fn.template operator()<c64>(samples, dim, pool);
            default: return ffi::Error::InvalidArgument("unsupported data dtype");
        }
    } catch (const std::exception& err) {
        return ffi::Error::InvalidArgument(err.what());
    } catch (...) {
        return ffi::Error::InvalidArgument(std::string(unknown_error));
    }
}

#define MAGNUS_ELEMENT_TYPE_DISPATCH(element_type, fn, ...) \
    switch (element_type) {                                 \
        case ffi::F32:                                      \
            return fn<f32>(__VA_ARGS__);                    \
        case ffi::F64:                                      \
            return fn<f64>(__VA_ARGS__);                    \
        case ffi::C64:                                      \
            return fn<c32>(__VA_ARGS__);                    \
        case ffi::C128:                                     \
            return fn<c64>(__VA_ARGS__);                    \
        default:                                            \
            return ffi::Error::InvalidArgument("unsupported data dtype"); \
    }

ffi::Error matrix_dispatch(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view matrix_backend,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::Result<ffi::AnyBuffer> out
) {
    return checked_dispatch<false, JaxCall::Forward>(
        n, op_attr, thread_pool, data, out, std::nullopt, std::nullopt, nullptr,
        "unknown magnus matrix FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return matrix_impl<NumT>(n, op_attr, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, out, pool);
        }
    );
}

ffi::Error matrix_dispatch_fwd(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view matrix_backend,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::Result<ffi::AnyBuffer> out,
    ffi::Result<ffi::AnyBuffer> carry_out
) {
    return checked_dispatch<false, JaxCall::ForwardCarry>(
        n, op_attr, thread_pool, data, out, std::nullopt, std::nullopt, &carry_out,
        "unknown magnus matrix forward FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return matrix_impl_fwd<NumT>(n, op_attr, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, out, carry_out, pool);
        }
    );
}

ffi::Error spacecurve_dispatch(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::Result<ffi::AnyBuffer> out
) {
    return checked_dispatch<true, JaxCall::Forward>(
        n, op_attr, thread_pool, data, out, std::nullopt, std::nullopt, nullptr,
        "unknown magnus spacecurve FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return spacecurve_impl<NumT>(n, op_attr, t0, tf, integrator, gl_backend, samples, data, out, pool);
        }
    );
}

ffi::Error matrix_dispatch_bwd(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view matrix_backend,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::AnyBuffer cotangent,
    std::optional<ffi::AnyBuffer> carry,
    ffi::Result<ffi::AnyBuffer> out
) {
    return checked_dispatch<false, JaxCall::VJP>(
        n, op_attr, thread_pool, data, out, cotangent, carry, nullptr,
        "unknown magnus matrix backward FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return matrix_impl_bwd<NumT>(n, op_attr, t0, tf, matrix_backend, integrator, gl_backend, samples, dim, data, cotangent, carry, out, pool);
        }
    );
}

ffi::Error spacecurve_dispatch_bwd(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::AnyBuffer cotangent,
    std::optional<ffi::AnyBuffer> carry,
    ffi::Result<ffi::AnyBuffer> out
) {
    return checked_dispatch<true, JaxCall::VJP>(
        n, op_attr, thread_pool, data, out, cotangent, carry, nullptr,
        "unknown magnus SpaceCurve backward FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return spacecurve_impl_bwd<NumT>(n, op_attr, t0, tf, integrator, gl_backend, samples, data, cotangent, carry, out, pool);
        }
    );
}

ffi::Error spacecurve_dispatch_fwd(
    size_t n,
    std::string_view op_attr,
    double t0,
    double tf,
    std::string_view integrator,
    std::string_view gl_backend,
    ffi::ThreadPool thread_pool,
    ffi::AnyBuffer data,
    ffi::Result<ffi::AnyBuffer> out,
    ffi::Result<ffi::AnyBuffer> carry_out
) {
    return checked_dispatch<true, JaxCall::ForwardCarry>(
        n, op_attr, thread_pool, data, out, std::nullopt, std::nullopt, &carry_out,
        "unknown magnus spacecurve forward FFI error",
        [&]<Numeric NumT>(size_t samples, size_t dim, XlaGLThreadPool& pool) {
            return spacecurve_impl_fwd<NumT>(n, op_attr, t0, tf, integrator, gl_backend, samples, data, out, carry_out, pool);
        }
    );
}

#undef MAGNUS_ELEMENT_TYPE_DISPATCH

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_matrix,
    matrix_dispatch,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("matrix_backend")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_matrix_fwd,
    matrix_dispatch_fwd,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("matrix_backend")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_spacecurve,
    spacecurve_dispatch,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_spacecurve_fwd,
    spacecurve_dispatch_fwd,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_matrix_bwd,
    matrix_dispatch_bwd,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("matrix_backend")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .OptionalArg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    magnus_spacecurve_bwd,
    spacecurve_dispatch_bwd,
    ffi::Ffi::Bind()
        .Attr<size_t>("n")
        .Attr<std::string_view>("op")
        .Attr<double>("t0")
        .Attr<double>("tf")
        .Attr<std::string_view>("integrator")
        .Attr<std::string_view>("gl_backend")
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .OptionalArg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

template <typename T>
py::capsule encapsulate_ffi_handler(T* fn) {
    static_assert(
        std::is_invocable_r_v<XLA_FFI_Error*, T, XLA_FFI_CallFrame*>,
        "encapsulated function must be an XLA FFI handler"
    );

    return py::capsule(reinterpret_cast<void*>(fn));
}

py::dict registrations() {
    py::dict targets;
    targets["magnus_matrix"] = encapsulate_ffi_handler(magnus_matrix);
    targets["magnus_matrix_fwd"] = encapsulate_ffi_handler(magnus_matrix_fwd);
    targets["magnus_spacecurve"] = encapsulate_ffi_handler(magnus_spacecurve);
    targets["magnus_spacecurve_fwd"] = encapsulate_ffi_handler(magnus_spacecurve_fwd);
    targets["magnus_matrix_bwd"] = encapsulate_ffi_handler(magnus_matrix_bwd);
    targets["magnus_spacecurve_bwd"] = encapsulate_ffi_handler(magnus_spacecurve_bwd);
    return targets;
}

}

void bind(py::module_& m) {
    m.def( "registrations", &registrations, "Return JAX FFI CPU target registrations." );
}

}
