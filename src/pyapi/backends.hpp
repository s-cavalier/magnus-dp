#ifndef __BACKEND_COMPOSER_HPP__
#define __BACKEND_COMPOSER_HPP__
#include "dispatch.hpp"
#include "integration/backends.hpp"
#include "linalg/backends.hpp"
#include "gausslegendre_backends.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace Magnus {

    std::unique_ptr<KernelPlan> make_plan(Params& p, size_t num_idx, size_t mat_idx, size_t int_idx, size_t gl_idx, bool vjp_record, Dispatch::KernelOp op);
    std::unique_ptr<KernelPlan> make_vjp_plan(VJPParams& p, size_t num_idx, size_t mat_idx, size_t int_idx, size_t gl_idx, Dispatch::KernelOp op);

    namespace detail {

        template <class ParamsT, class Factory>
        std::unique_ptr<Magnus::KernelPlan> dispatch_plan(
            ParamsT& p,
            size_t num_idx,
            size_t mat_idx,
            size_t int_idx,
            Factory&& factory
        ) {
            using namespace Magnus;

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

    template <class GLIntegrator>
    std::unique_ptr<KernelPlan> make_plan_with_gl(
        Params& p, size_t num_idx, size_t mat_idx, size_t int_idx,
        bool vjp_record, Dispatch::KernelOp op, GLIntegrator glintegrator
    ) {
        const size_t kernel_idx = static_cast<size_t>(op);
        if (!Dispatch::kernel_enabled(op)) throw std::invalid_argument("kernel operation was not compiled into this build");

        return detail::dispatch_plan(p, num_idx, mat_idx, int_idx, [&]<Integrator Int>() -> std::unique_ptr<KernelPlan> {
#if MAGNUS_ENABLE_VJP
            if (vjp_record) {
                if (kernel_idx >= kernels<Int, GLIntegrator, true>.size()) throw std::invalid_argument("invalid kernel operation");
                return std::make_unique<TypedKernelPlan<Int, GLIntegrator>>(
                    std::move(p), std::move(glintegrator), kernels<Int, GLIntegrator, true>[kernel_idx]
                );
            }
#else
            if (vjp_record) throw std::invalid_argument("VJP support was not compiled into this build");
#endif
            if (kernel_idx >= kernels<Int, GLIntegrator, false>.size()) throw std::invalid_argument("invalid kernel operation");
            return std::make_unique<TypedKernelPlan<Int, GLIntegrator>>(
                std::move(p), std::move(glintegrator), kernels<Int, GLIntegrator, false>[kernel_idx]
            );
        });
    }

    template <class GLIntegrator>
    std::unique_ptr<KernelPlan> make_vjp_plan_with_gl(
        VJPParams& p, size_t num_idx, size_t mat_idx, size_t int_idx,
        Dispatch::KernelOp op, GLIntegrator glintegrator
    ) {
#if MAGNUS_ENABLE_VJP
        const size_t kernel_idx = static_cast<size_t>(op);
        if (!Dispatch::kernel_enabled(op)) throw std::invalid_argument("kernel operation was not compiled into this build");
        return detail::dispatch_plan(p, num_idx, mat_idx, int_idx, [&]<Integrator Int>() -> std::unique_ptr<KernelPlan> {
            if (kernel_idx >= vjp_kernels<Int, GLIntegrator>.size()) throw std::invalid_argument("invalid kernel operation");
            return std::make_unique<TypedVJPKernelPlan<Int, GLIntegrator>>(
                std::move(p), std::move(glintegrator), vjp_kernels<Int, GLIntegrator>[kernel_idx]
            );
        });
#else
        (void)p; (void)num_idx; (void)mat_idx; (void)int_idx; (void)op; (void)glintegrator;
        throw std::invalid_argument("VJP support was not compiled into this build");
#endif
    }

    namespace detail {

        struct MatrixInputShape {
            size_t samples;
            size_t dim;
        };

        struct SpaceCurveInputShape {
            size_t samples;
        };

        template <class T>
        inline size_t checked_shape_extent(T value, std::string_view name) {
            static_assert(std::is_integral_v<T>, "shape extents must be integral");

            if constexpr (std::is_signed_v<T>) {
                if (value < 0) throw std::invalid_argument(std::string(name) + " must be non-negative");
            }

            using UnsignedT = std::make_unsigned_t<T>;
            constexpr size_t max_size = std::numeric_limits<size_t>::max();
            if (static_cast<UnsignedT>(value) > max_size) {
                throw std::invalid_argument(std::string(name) + " is too large");
            }

            return static_cast<size_t>(value);
        }

        inline size_t checked_matrix_entry_count(size_t samples, size_t dim) {
            if (dim != 0 && dim > std::numeric_limits<size_t>::max() / dim) throw std::invalid_argument("matrix dimension is too large");
            size_t matrix_size = dim * dim;
            if (samples != 0 && matrix_size > std::numeric_limits<size_t>::max() / samples) throw std::invalid_argument("input shape is too large");
            return samples * matrix_size;
        }

        inline void checked_spacecurve_entry_count(size_t samples) {
            if (samples > std::numeric_limits<size_t>::max() / 3) throw std::invalid_argument("input shape is too large");
        }

        inline size_t output_count(Dispatch::KernelOp op, size_t n) {
            switch (op) {
                case Dispatch::KernelOp::ONE:
                case Dispatch::KernelOp::SUM:
                    return 1;
                case Dispatch::KernelOp::MANY:
                    return n;
            }

            throw std::invalid_argument("invalid kernel operation");
        }

        inline size_t output_count(std::string_view op, size_t n) {
            return output_count(Dispatch::op_from_str(op), n);
        }

        inline std::vector<size_t> matrix_output_shape(Dispatch::KernelOp op, size_t n, size_t dim) {
            if (op == Dispatch::KernelOp::MANY) return {n, dim, dim};

            if (op == Dispatch::KernelOp::ONE || op == Dispatch::KernelOp::SUM) return {dim, dim};

            throw std::invalid_argument("invalid kernel operation");
        }

        inline std::vector<size_t> matrix_output_shape(std::string_view op, size_t n, size_t dim) {
            return matrix_output_shape(Dispatch::op_from_str(op), n, dim);
        }

        inline std::vector<size_t> spacecurve_output_shape(Dispatch::KernelOp op, size_t n) {
            if (op == Dispatch::KernelOp::MANY) return {n, 3};

            if (op == Dispatch::KernelOp::ONE || op == Dispatch::KernelOp::SUM) return {3};

            throw std::invalid_argument("invalid kernel operation");
        }

        inline std::vector<size_t> spacecurve_output_shape(std::string_view op, size_t n) {
            return spacecurve_output_shape(Dispatch::op_from_str(op), n);
        }

        inline std::vector<size_t> vjp_data_shape(size_t n, size_t samples, size_t dim) {
            return {gl_max_n(n), total_orders(n), samples, dim, dim};
        }

        template <class Shape>
        inline MatrixInputShape matrix_input_shape(size_t n, const Shape& shape) {
            if (n == 0) throw std::invalid_argument("n must be at least 1");
            if (shape.size() != 3) throw std::invalid_argument("data must have shape (samples, dim, dim)");

            const size_t samples = checked_shape_extent(shape[0], "sample count");
            const size_t rows = checked_shape_extent(shape[1], "matrix row count");
            const size_t cols = checked_shape_extent(shape[2], "matrix column count");

            if (samples < 2) throw std::invalid_argument("data must contain at least two samples");
            if (rows == 0 || cols != rows) throw std::invalid_argument("data must contain square matrices");

            checked_matrix_entry_count(samples, rows);
            return {samples, rows};
        }

        template <class Shape>
        inline SpaceCurveInputShape spacecurve_input_shape(size_t n, const Shape& shape) {
            if (n == 0) throw std::invalid_argument("n must be at least 1");
            if (shape.size() != 2) throw std::invalid_argument("data must have shape (samples, 3)");

            const size_t samples = checked_shape_extent(shape[0], "sample count");
            const size_t width = checked_shape_extent(shape[1], "spacecurve width");

            if (samples < 2) throw std::invalid_argument("data must contain at least two samples");
            if (width != 3) throw std::invalid_argument("data must have shape (samples, 3)");

            checked_spacecurve_entry_count(samples);
            return {samples};
        }

        template <class Shape>
        inline void validate_shape(const Shape& actual, const std::vector<size_t>& expected, std::string_view message) {
            if (actual.size() != expected.size()) throw std::invalid_argument(std::string(message));

            for (size_t i = 0; i < expected.size(); ++i) {
                if (checked_shape_extent(actual[i], "output shape extent") != expected[i]) {
                    throw std::invalid_argument(std::string(message));
                }
            }
        }

        template <class Shape>
        inline void validate_matrix_output_shape(Dispatch::KernelOp op, size_t n, size_t dim, const Shape& actual) {
            const std::vector<size_t> expected = matrix_output_shape(op, n, dim);
            validate_shape(actual, expected, op == Dispatch::KernelOp::MANY ? "many output must have shape (n, dim, dim)" : "one/sum output must have shape (dim, dim)");
        }

        template <class Shape>
        inline void validate_matrix_output_shape(std::string_view op, size_t n, size_t dim, const Shape& actual) {
            validate_matrix_output_shape(Dispatch::op_from_str(op), n, dim, actual);
        }

        template <class Shape>
        inline void validate_spacecurve_output_shape(Dispatch::KernelOp op, size_t n, const Shape& actual) {
            const std::vector<size_t> expected = spacecurve_output_shape(op, n);
            validate_shape(actual, expected, op == Dispatch::KernelOp::MANY ? "many spacecurve output must have shape (n, 3)" : "one/sum spacecurve output must have shape (3,)");
        }

        template <class Shape>
        inline void validate_spacecurve_output_shape(std::string_view op, size_t n, const Shape& actual) {
            validate_spacecurve_output_shape(Dispatch::op_from_str(op), n, actual);
        }

        template <class Shape>
        inline void validate_vjp_data_shape(size_t n, size_t samples, size_t dim, const Shape& actual) {
            validate_shape(actual, vjp_data_shape(n, samples, dim), "VJP data has an invalid shape");
        }

        inline void validate_raw_buffers(const void* in, const void* out) {
            if (in == nullptr) throw std::invalid_argument("input buffer must not be null");
            if (out == nullptr) throw std::invalid_argument("output buffer must not be null");
        }

        struct ForwardPlanFactory {
            size_t mat_idx, int_idx, gl_idx;
            bool record_vjp;
            Dispatch::KernelOp op;

            std::unique_ptr<KernelPlan> operator()(Params& params, size_t num_idx) const {
                return make_plan(params, num_idx, mat_idx, int_idx, gl_idx, record_vjp, op);
            }
        };

        struct VJPPlanFactory {
            size_t mat_idx, int_idx, gl_idx;
            Dispatch::KernelOp op;

            std::unique_ptr<KernelPlan> operator()(VJPParams& params, size_t num_idx) const {
                return make_vjp_plan(params, num_idx, mat_idx, int_idx, gl_idx, op);
            }
        };

        template <Numeric NumT, class ParamsT, class Factory>
        void run_raw(
            ParamsT params,
            Factory&& factory,
            const api_erased_allocator_t& alloc = api_erased_allocator_t()
        ) {
            const size_t num_idx = NumBackends::resolve(type_name_v<NumT>);
            std::unique_ptr<KernelPlan> plan = std::forward<Factory>(factory)(params, num_idx);
            plan->run(alloc);
        }

        template <Numeric NumT>
        std::vector<NumT> pack_spacecurve(const NumT* in, size_t count) {
            std::vector<NumT> padded(count * 4);
            for (size_t i = 0; i < count; ++i) {
                padded[4 * i] = NumT{0};
                padded[4 * i + 1] = in[3 * i];
                padded[4 * i + 2] = in[3 * i + 1];
                padded[4 * i + 3] = in[3 * i + 2];
            }
            return padded;
        }

        template <Numeric NumT>
        void unpack_spacecurve(const NumT* padded, NumT* out, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                out[3 * i] = padded[4 * i + 1];
                out[3 * i + 1] = padded[4 * i + 2];
                out[3 * i + 2] = padded[4 * i + 3];
            }
        }

        template <Numeric NumT, class Factory>
        void run_spacecurve_raw(
            Params params,
            Dispatch::KernelOp op,
            Factory&& factory,
            const api_erased_allocator_t& alloc = api_erased_allocator_t()
        ) {
            auto& data = std::get<DefaultData<NumT>>(params.data);
            const size_t result_count = output_count(op, params.n);
            std::vector<NumT> padded_in = pack_spacecurve(data.in, params.samples);
            std::vector<NumT> padded_out(result_count * 4);
            NumT* out = data.out;
            NumT* carry = data.vjp_data;
            params.data = DefaultData<NumT>{padded_in.data(), padded_out.data(), carry};
            params.dim = 2;
            run_raw<NumT>(std::move(params), std::forward<Factory>(factory), alloc);
            unpack_spacecurve(padded_out.data(), out, result_count);
        }

        template <Numeric NumT, class Factory>
        void run_spacecurve_raw(
            VJPParams params,
            Dispatch::KernelOp op,
            Factory&& factory,
            const api_erased_allocator_t& alloc = api_erased_allocator_t()
        ) {
            auto& data = std::get<VJPData<NumT>>(params.data);
            const size_t result_count = output_count(op, params.n);
            const size_t samples = params.samples;
            std::vector<NumT> padded_in = pack_spacecurve(data.in, samples);
            std::vector<NumT> padded_cotangent = pack_spacecurve(data.cotangent, result_count);
            std::vector<NumT> padded_out(samples * 4);
            NumT* out = data.out;
            NumT* carry = data.carry;
            params.data = VJPData<NumT>{padded_in.data(), padded_cotangent.data(), padded_out.data(), carry};
            params.dim = 2;
            run_raw<NumT>(std::move(params), std::forward<Factory>(factory), alloc);
            unpack_spacecurve(padded_out.data(), out, samples);
        }

    }

}

#endif
