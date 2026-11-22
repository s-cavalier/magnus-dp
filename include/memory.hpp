#ifndef MAGNUS_MEMORY_HPP
#define MAGNUS_MEMORY_HPP

#include <cstddef>
#include <functional>
#include <limits>
#include <new>
#include <memory>
#include <utility>
#include "integration/integrate.hpp"

namespace Magnus {

    static constexpr size_t DEFAULT_ALIGNMENT = 32;
    static constexpr size_t CACHE_LINE_ALIGNMENT = std::hardware_constructive_interference_size;

    template <class BufferT, class AllocatorT = std::allocator<BufferT>>
    class MemoryBuffer {
        using traits_t = std::allocator_traits<AllocatorT>;

        [[no_unique_address]] AllocatorT allocator;
        BufferT* buf;
        size_t capacity;
        size_t offset;

        template <class ValueT, size_t Alignment = DEFAULT_ALIGNMENT> requires ( Alignment >= DEFAULT_ALIGNMENT && ( ( Alignment & (Alignment - 1) ) == 0 ) )
        ValueT* alloc(size_t num) {
            if (num == 0) throw std::bad_alloc();

            size_t bytes = sizeof(ValueT) * num;
            std::byte* begin = reinterpret_cast<std::byte*>(buf);
            std::byte* current = begin + offset;
            size_t space = capacity * sizeof(BufferT) - offset;
            void* aligned_ptr = current;

            if ( !std::align( Alignment, bytes, aligned_ptr, space ) ) throw std::bad_alloc();

            std::byte* aligned_byte_ptr = static_cast<std::byte*>(aligned_ptr);
            offset = ( aligned_byte_ptr - begin ) + bytes;

            return reinterpret_cast<ValueT*>(aligned_ptr);
        }

    public:
        MemoryBuffer(size_t capacity_bytes, const AllocatorT& allocator = AllocatorT())
            : allocator(allocator),
            buf(nullptr),
            capacity(0),
            offset(0)
        {
            if (capacity_bytes > std::numeric_limits<size_t>::max() - (sizeof(BufferT) - 1)) {
                throw std::bad_alloc();
            }

            capacity = (capacity_bytes + sizeof(BufferT) - 1) / sizeof(BufferT);
            if (capacity != 0) buf = traits_t::allocate(this->allocator, capacity);
        }

        ~MemoryBuffer() {
            if (buf != nullptr) traits_t::deallocate(allocator, buf, capacity);
        }

        void reset() {
            offset = 0;
        }

        MemoryBuffer(const MemoryBuffer&) = delete;
        MemoryBuffer& operator=(const MemoryBuffer&) = delete;
        MemoryBuffer(MemoryBuffer&& other) = delete;
        MemoryBuffer& operator=(MemoryBuffer&& other) = delete;

        template <class ValueT, size_t Alignment = DEFAULT_ALIGNMENT>
        class Allocator {
            friend class MemoryBuffer;

            std::reference_wrapper<MemoryBuffer> buffer;

            Allocator(MemoryBuffer& buf) : buffer(buf) {}

        public:
            using value_type = ValueT;
            using propagate_on_container_copy_assignment = std::true_type;
            using propagate_on_container_move_assignment = std::true_type;
            using propagate_on_container_swap = std::true_type;
            using is_always_equal = std::false_type;

            template <class U, size_t UAlignment = Alignment>
            Allocator(const Allocator<U, UAlignment>& other) : buffer(other.buffer.get()) {}
            template<class U, size_t UAlignment = Alignment> struct rebind { using other = Allocator<U, UAlignment>; };

            ValueT* allocate(size_t n) {
                return buffer.get().template alloc<ValueT, Alignment>(n);
            }

            void deallocate([[maybe_unused]] ValueT* p, [[maybe_unused]] size_t n) {}  // no-op for bump allocator

            bool operator==(const Allocator& other) const {
                return &buffer.get() == &other.buffer.get();
            }

            bool operator!=(const Allocator& other) const {
                return !(*this == other);
            }
        };

        template <class ValueT, size_t Alignment = DEFAULT_ALIGNMENT>
        Allocator<ValueT, Alignment> get_allocator() {
            return Allocator<ValueT, Alignment>(*this);
        }
    };

    template <class T, class AllocatorT>
    class AllocatedArray {
        using traits_t = std::allocator_traits<AllocatorT>;

        [[no_unique_address]] AllocatorT allocator;
        T* m_data = nullptr;
        size_t m_cap = 0;
        size_t m_size = 0;

    public:
        AllocatedArray(size_t capacity, const AllocatorT& alloc) :
            allocator(alloc),
            m_cap(capacity)
        {
            if (m_cap != 0) m_data = traits_t::allocate(allocator, m_cap);
        }

        ~AllocatedArray() {
            while (m_size != 0) {
                --m_size;
                traits_t::destroy(allocator, m_data + m_size);
            }
            if (m_data != nullptr) traits_t::deallocate(allocator, m_data, m_cap);
        }

        AllocatedArray(const AllocatedArray&) = delete;
        AllocatedArray& operator=(const AllocatedArray&) = delete;
        AllocatedArray(AllocatedArray&&) = delete;
        AllocatedArray& operator=(AllocatedArray&&) = delete;

        template <class... Args>
        T& emplace_back(Args&&... args) {
            if (m_size == m_cap) throw std::bad_alloc();
            T* result = m_data + m_size;
            traits_t::construct(allocator, result, std::forward<Args>(args)...);
            ++m_size;
            return *result;
        }

        T& operator[](size_t index) { return m_data[index]; }
        const T& operator[](size_t index) const { return m_data[index]; }
        T& back() { return m_data[m_size - 1]; }
        const T& back() const { return m_data[m_size - 1]; }
        size_t size() const { return m_size; }
    };

    constexpr size_t gl_max_n(size_t n) {
        return (n + 1) / 2;
    }

    constexpr size_t total_orders(size_t n) {
        return n - 1;
    }

    template <class AllocatorT>
    class AllocatorDeleter {
        [[no_unique_address]] AllocatorT m_alloc;
        size_t m_count;

    public:
        using pointer = typename std::allocator_traits<AllocatorT>::pointer;

        AllocatorDeleter(const AllocatorT& alloc, size_t count) :
            m_alloc(alloc),
            m_count(count) {}

        void operator()(pointer ptr) {
            if (ptr != nullptr) std::allocator_traits<AllocatorT>::deallocate(m_alloc, ptr, m_count);
        }

        const AllocatorT& allocator() const { return m_alloc; }
        size_t count() const { return m_count; }
    };

    template <class T, class AllocatorT = std::allocator<T>>
    auto allocate_unique(size_t count, AllocatorT alloc = AllocatorT()) {
        using traits_t = std::allocator_traits<AllocatorT>;
        using value_t = typename traits_t::value_type;

        typename traits_t::pointer ptr = traits_t::allocate(alloc, count);
        return std::unique_ptr<T, AllocatorDeleter<AllocatorT>>(
            ptr,
            AllocatorDeleter<AllocatorT>(alloc, count)
        );
    }

    template <Integrator Int>
    struct alignas(CACHE_LINE_ALIGNMENT) FwdPathWorkspace {
        using NumT = typename Int::numeric_t;
        using PolicyT = typename Int::matrix_policy_t;
        using MatrixT = typename Int::matrix_t;
        using AllocT = typename Int::allocator_t;

        Int integrator;
        MatrixT temp;
        DynMatrixSpan<NumT, PolicyT, AllocT> Y;
        DynMatrix<NumT, PolicyT, AllocT> total_copy;

        FwdPathWorkspace(size_t dim, size_t samples, const AllocT& alloc) :
            integrator(dim, alloc),
            temp(integrator.borrow_scratch()),
            Y(dim, samples, alloc),
            total_copy(dim, alloc) {}
    };

    template <Integrator Int>
    struct alignas(CACHE_LINE_ALIGNMENT) FwdWorkspace : FwdPathWorkspace<Int> {
        using BaseT = FwdPathWorkspace<Int>;
        using NumT = typename BaseT::NumT;
        using MatrixSpanT = typename Int::matrix_span_t;
        using AllocT = typename BaseT::AllocT;

        MatrixSpanT partial_out;

        FwdWorkspace(size_t dim, size_t samples, size_t output_count, NumT* p_out, const AllocT& alloc ) :
            BaseT(dim, samples, alloc),
            partial_out(p_out, dim, output_count)
        {
            partial_out.zero();
        }
    };

    template <Integrator Int>
    struct alignas(CACHE_LINE_ALIGNMENT) VJPWorkspace {
        using NumT = typename Int::numeric_t;
        using PolicyT = typename Int::matrix_policy_t;
        using MatrixT = typename Int::matrix_t;
        using MatrixSpanT = typename Int::matrix_span_t;
        using AllocT = typename Int::allocator_t;

        Int integrator;
        MatrixT temp;
        DynMatrixSpan<NumT, PolicyT, AllocT> barY;
        MatrixSpanT dA;

        VJPWorkspace(size_t dim, size_t samples, NumT* p_dA, const AllocT& alloc) :
            integrator(dim, alloc),
            temp(integrator.borrow_scratch()),
            barY(dim, samples, alloc),
            dA(p_dA, dim, samples) {}
    };

    template <Integrator Int, size_t Alignment = CACHE_LINE_ALIGNMENT>
    constexpr size_t fwd_workspace_buffer_bytes(
        size_t worker_count,
        size_t dim,
        size_t output_count
    ) {
        if (worker_count <= 1) return 0;

        using NumT = typename Int::numeric_t;
        size_t output_bytes = dim * dim * output_count * sizeof(NumT);

        return (worker_count - 1) * (output_bytes + Alignment - 1);
    }

    template <Integrator Int, size_t Alignment = CACHE_LINE_ALIGNMENT>
    constexpr size_t vjp_workspace_buffer_bytes(
        size_t worker_count,
        size_t dim,
        size_t samples
    ) {
        if (worker_count <= 1) return 0;

        using NumT = typename Int::numeric_t;
        size_t output_bytes = dim * dim * samples * sizeof(NumT);
        return (worker_count - 1) * (output_bytes + Alignment - 1);
    }

}

#endif
