import torch
import triton
import triton.language as tl

@triton.jit
def _attention_forward_inner(
    O_block,
    l_i,
    m_i,
    Q_block,
    K_block_ptr,
    V_block_ptr,
    block_index_q,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_KV: tl.constexpr,
    STAGE: tl.constexpr,
    q_offset: tl.constexpr,
    kv_offset: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    softmax_scale
):
    if STAGE == 1:
        lo, hi = 0, block_index_q * BLOCK_SIZE_Q
    elif STAGE == 2:
        lo, hi = block_index_q * BLOCK_SIZE_Q, (block_index_q + 1) * BLOCK_SIZE_Q
        lo = tl.multiple_of(lo, BLOCK_SIZE_Q)
    else:
        lo, hi = 0, SEQ_LEN

    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    for start_kv in range(lo, hi, BLOCK_SIZE_KV):
        start_kv = tl.multiple_of(start_kv, BLOCK_SIZE_KV)

        K_block = tl.load(K_block_ptr)
        QK_block = tl.dot(Q_block, K_block)

        if STAGE == 2:
            mask = q_offset[:, None] >= (start_kv + kv_offset[None, :])
            QK_block = QK_block * softmax_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(QK_block, 1))
            QK_block -= m_ij[:, None]
        else:
            QK_block = QK_block * softmax_scale
            m_ij = tl.maximum(m_i, tl.max(QK_block, 1))
            QK_block -= m_ij[:, None]

        P_block = tl.math.exp(QK_block)
        l_ij = tl.sum(P_block, 1)

        correction_factor = tl.math.exp(m_i - m_ij)
        
        l_i = l_i * correction_factor + l_ij

        V_block = tl.load(V_block_ptr)

        P_block = P_block.to(tl.float16)

        O_block = O_block * correction_factor[:, None]
        O_block = tl.dot(P_block, V_block, O_block)

        m_i = m_ij

        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_SIZE_KV, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_SIZE_KV))
    
    return O_block, l_i, m_i

@triton.autotune(
    [
        triton.Config(
            {"BLOCK_SIZE_Q": BLOCK_SIZE_Q, "BLOCK_SIZE_KV": BLOCK_SIZE_KV},
            num_stages = num_stages,
            num_warps = num_warps
        )
        for BLOCK_SIZE_Q in [64, 128]
        for BLOCK_SIZE_KV in [32, 64]
        for num_stages in [3, 4, 7]
        for num_warps in [2, 4]
    ],
    key = ["SEQ_LEN", "HEAD_DIM"]
)

@triton.jit
def _attention_forward(
    Q,
    K,
    V,
    softmax_scale,
    M,
    O,
    stride_Q_batch,
    stride_Q_head,
    stride_Q_seq,
    stride_Q_dim,
    stride_K_batch,
    stride_K_head,
    stride_K_seq,
    stride_K_dim,
    stride_V_batch,
    stride_V_head,
    stride_V_seq,
    stride_V_dim,
    stride_O_batch,
    stride_O_head,
    stride_O_seq,
    stride_O_dim,
    BATCH_SIZE,
    NUM_HEADS: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_KV: tl.constexpr
):
    tl.static_assert(BLOCK_SIZE_KV <= HEAD_DIM)

    block_index_q = tl.program_id(0)
    batch_head_index = tl.program_id(1)

    batch_index = batch_head_index // NUM_HEADS
    head_index = batch_head_index % NUM_HEADS

    qkv_offset = (batch_index.to(tl.int64) * stride_Q_batch + head_index.to(tl.int64) * stride_Q_head)

    Q_block_ptr = tl.make_block_ptr(
        base = Q + qkv_offset,
        shape = (SEQ_LEN, HEAD_DIM),
        strides = (stride_Q_seq, stride_Q_dim),
        offsets = (block_index_q * BLOCK_SIZE_Q, 0),
        block_shape = (BLOCK_SIZE_Q, HEAD_DIM),
        order = (1, 0)
    )

    V_block_ptr = tl.make_block_ptr(
        base = V + qkv_offset,
        shape = (SEQ_LEN, HEAD_DIM),
        strides = (stride_V_seq, stride_V_dim),
        offsets = (0, 0),
        block_shape = (BLOCK_SIZE_KV, HEAD_DIM),
        order = (1, 0)
    )

    K_block_ptr = tl.make_block_ptr(
        base = K + qkv_offset,
        shape = (HEAD_DIM, SEQ_LEN),
        strides = (stride_K_dim, stride_K_seq),
        offsets = (0, 0),
        block_shape = (HEAD_DIM, BLOCK_SIZE_KV),
        order = (1, 0)
    )

    O_block_ptr = tl.make_block_ptr(
        base = O + qkv_offset,
        shape = (SEQ_LEN, HEAD_DIM),
        strides = (stride_O_seq, stride_O_dim),
        offsets = (block_index_q * BLOCK_SIZE_Q, 0),
        block_shape = (BLOCK_SIZE_Q, HEAD_DIM),
        order = (1, 0)
    )

    q_offset = block_index_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    kv_offset = tl.arange(0, BLOCK_SIZE_KV)

    m_i = tl.zeros([BLOCK_SIZE_Q], dtype = tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_SIZE_Q], dtype = tl.float32) + 1

    O_block = tl.zeros([BLOCK_SIZE_Q, HEAD_DIM], dtype = tl.float32)

    Q_block = tl.load(Q_block_ptr)

    if STAGE == 1 or STAGE == 3:
        O_block, l_i, m_i = _attention_forward_inner(
            O_block,
            l_i,
            m_i,
            Q_block,
            K_block_ptr,
            V_block_ptr,
            block_index_q,
            BLOCK_SIZE_Q,
            BLOCK_SIZE_KV,
            4 - STAGE,
            q_offset,
            kv_offset,
            SEQ_LEN,
            softmax_scale
        )
    
    if STAGE == 3:
        O_block, l_i, m_i = _attention_forward_inner(
            O_block,
            l_i,
            m_i,
            Q_block,
            K_block_ptr,
            V_block_ptr,
            block_index_q,
            BLOCK_SIZE_Q,
            BLOCK_SIZE_KV,
            2,
            q_offset,
            kv_offset,
            SEQ_LEN,
            softmax_scale
        )

    m_i += tl.math.log(l_i)

    O_block = O_block / l_i[:, None]

    m_ptrs = M + batch_head_index * SEQ_LEN + q_offset
    tl.store(m_ptrs, m_i)
    tl.store(O_block_ptr, O_block.to(O.type.element_ty))

@triton.jit
def _attention_backward_preprocess(
    O,
    dO,
    D,
    SEQ_LEN,
    BLOCK_SIZE_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr
):
    block_index_o = tl.program_id(0)
    o_offset = block_index_o * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    batch_head_index = tl.program_id(1)
    head_dim_offset = tl.arange(0, HEAD_DIM)

    O_block = tl.load(
        O 
        + batch_head_index * SEQ_LEN * HEAD_DIM
        + o_offset[:, None] * HEAD_DIM
        + head_dim_offset[None, :]
    )

    dO_block = tl.load(
        dO 
        + batch_head_index * SEQ_LEN * HEAD_DIM
        + o_offset[:, None] * HEAD_DIM
        + head_dim_offset[None, :]
    ).to(tl.float32)

    D_block = tl.sum(dO_block * O_block, axis = 1)
    D_block_ptrs = D + batch_head_index * SEQ_LEN + o_offset
    tl.store(D_block_ptrs, D_block)

@triton.jit
def _attention_backward_dk_dv(
    Q,
    K,
    V,
    softmax_scale,
    dO,
    dQ,
    dK,
    dV,
    M,
    D,
    stride_batch,
    stride_head,
    stride_seq,
    stride_dim,
    NUM_HEADS,
    SEQ_LEN,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr
):
    batch_head_index = tl.program_id(1)
    batch_index = batch_head_index // NUM_HEADS
    head_index = batch_head_index % NUM_HEADS
    batch_head_offset = (stride_batch * batch_index + stride_head * head_index).to(tl.int64)

    batch_head_seq_offset = (batch_head_index * SEQ_LEN).to(tl.int64)

    Q += batch_head_offset
    K += batch_head_offset
    V += batch_head_offset
    dQ += batch_head_offset
    dK += batch_head_offset
    dV += batch_head_offset
    dO += batch_head_offset

    M += batch_head_seq_offset
    D += batch_head_seq_offset

    dim_offset = tl.arange(0, HEAD_DIM)

    block_kv_index = tl.program_id(0)
    start_kv = block_kv_index * BLOCK_KV

    kv_offset = start_kv + tl.arange(0, BLOCK_KV)

    dV_block = tl.zeros([BLOCK_KV, HEAD_DIM], dtype = tl.float32)
    dK_block = tl.zeros([BLOCK_KV, HEAD_DIM], dtype = tl.float32)

    K_block = tl.load(K + kv_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim)
    V_block = tl.load(V + kv_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim)

    q_offset = tl.arange(0, BLOCK_Q)

    qT_ptrs = Q + q_offset[None, :] * stride_seq + dim_offset[:, None] * stride_dim
    dO_ptrs = dO + q_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim

    q_current = 0
    num_steps = SEQ_LEN // BLOCK_Q
    for _ in range(num_steps):
        qT_block = tl.load(qT_ptrs)
        q_offset = q_current + tl.arange(0, BLOCK_Q)
        m = tl.load(M + q_offset)

        QK_T_block = (softmax_scale * tl.dot(K_block, qT_block))
        P_T_block = tl.math.exp(QK_T_block - m[None, :])

        if STAGE == 3:
            mask_block = (q_offset[None, :] >= kv_offset[:, None])
            P_T_block = tl.where(mask_block, P_T_block, 0.0)

        dO_block = tl.load(dO_ptrs)
        dV_block += tl.dot(P_T_block.to(tl.float16), dO_block)

        Di = tl.load(D + q_offset)

        dpT_block = tl.dot(V_block, tl.trans(dO_block)).to(tl.float32)

        dS_T_block = P_T_block * (dpT_block - Di[None, :])
        dS_T_block = dS_T_block.to(tl.float16)

        dK_block += softmax_scale * tl.dot(dS_T_block, tl.trans(qT_block))

        q_current += BLOCK_Q
        qT_ptrs += BLOCK_Q * stride_seq
        dO_ptrs += BLOCK_Q * stride_seq

    dV_block_ptrs = dV + kv_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim
    tl.store(dV_block_ptrs, dV_block)

    dK_block_ptrs = dK + kv_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim
    tl.store(dK_block_ptrs, dK_block)

@triton.jit
def _attention_backward_dq(
    Q,
    K,
    V,
    softmax_scale,
    dO,
    dQ,
    dK,
    dV,
    M,
    D,
    stride_batch,
    stride_head,
    stride_seq,
    stride_dim,
    NUM_HEADS,
    SEQ_LEN,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr
):
    batch_head_index = tl.program_id(1)
    batch_index = batch_head_index // NUM_HEADS
    head_index = batch_head_index % NUM_HEADS

    batch_head_offset = (batch_index * stride_batch + head_index * stride_head).to(tl.int64)

    batch_head_seq_offset = (batch_head_index * SEQ_LEN).to(tl.int64)

    Q += batch_head_offset
    K += batch_head_offset
    V += batch_head_offset
    dQ += batch_head_offset
    dK += batch_head_offset
    dV += batch_head_offset
    dO += batch_head_offset

    M += batch_head_seq_offset
    D += batch_head_seq_offset

    block_q_index = tl.program_id(0)

    q_offset = block_q_index * BLOCK_Q + tl.arange(0, BLOCK_Q)
    dim_offset = tl.arange(0, HEAD_DIM)

    dQ_block = tl.zeros([BLOCK_Q, HEAD_DIM], dtype = tl.float32)

    Q_block = tl.load(Q + q_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim)
    dO_block = tl.load(dO + q_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim)

    M_block = tl.load(M + q_offset)
    M_block = M_block[:, None]

    kv_offset = tl.arange(0, BLOCK_KV)

    kT_ptrs = K + kv_offset[None, :] * stride_seq + dim_offset[:, None] * stride_dim
    vT_ptrs = V + kv_offset[None, :] * stride_seq + dim_offset[:, None] * stride_dim 

    Di = tl.load(D + q_offset)

    current_kv = 0
    num_steps = SEQ_LEN // BLOCK_KV
    for _ in range(num_steps):
        K_T_block = tl.load(kT_ptrs)
        V_T_block = tl.load(vT_ptrs)

        QK_block = softmax_scale * (tl.dot(Q_block, K_T_block))
        P_block = tl.math.exp(QK_block - M_block)

        if STAGE == 3:
            kv_offset = current_kv + tl.arange(0, BLOCK_KV)
            mask_block = q_offset[:, None] >= kv_offset[None, :]
            P_block = tl.where(mask_block, P_block, 0.0)
        
        dP_block = tl.dot(dO_block, V_T_block).to(tl.float32)
        dS_block = P_block * (dP_block - Di[:, None])
        dS_block = dS_block.to(tl.float16)

        dQ_block += (softmax_scale * tl.dot(dS_block, tl.trans(K_T_block)))

        current_kv += BLOCK_KV
        kT_ptrs += BLOCK_KV * stride_seq
        vT_ptrs += BLOCK_KV * stride_seq
    
    dQ_block_ptrs = dQ + q_offset[:, None] * stride_seq + dim_offset[None, :] * stride_dim
    tl.store(dQ_block_ptrs, dQ_block)


class TritonAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, Q, K, V, causal, softmax_scale):
        HEAD_DIM_Q, HEAD_DIM_K, HEAD_DIM_V = Q.shape[-1], K.shape[-1], V.shape[-1]

        BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM = Q.shape

        assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V

        O = torch.empty_like(Q)

        stage = 3 if causal else 1

        grid = lambda args: (triton.cdiv(SEQ_LEN, args["BLOCK_SIZE_Q"]), BATCH_SIZE * NUM_HEADS, 1)

        M = torch.empty((BATCH_SIZE, NUM_HEADS, SEQ_LEN), dtype = torch.float32, device = 'cuda')

        _attention_forward[grid](
            Q = Q,
            K = K,
            V = V,
            softmax_scale = softmax_scale,
            M = M,
            O = O,
            stride_Q_batch = Q.stride(0),
            stride_Q_head = Q.stride(1),
            stride_Q_seq = Q.stride(2),
            stride_Q_dim = Q.stride(3),
            stride_K_batch = K.stride(0),
            stride_K_head = K.stride(1),
            stride_K_seq = K.stride(2),
            stride_K_dim = K.stride(3),
            stride_V_batch = V.stride(0),
            stride_V_head = V.stride(1),
            stride_V_seq = V.stride(2),
            stride_V_dim = V.stride(3),
            stride_O_batch = O.stride(0),
            stride_O_head = O.stride(1),
            stride_O_seq = O.stride(2),
            stride_O_dim = O.stride(3),
            BATCH_SIZE = Q.shape[0],
            NUM_HEADS = Q.shape[1],
            SEQ_LEN = Q.shape[2],
            HEAD_DIM = Q.shape[-1],
            STAGE = stage
        )

        ctx.save_for_backward(Q, K, V, O, M)
        ctx.grid = grid
        ctx.softmax_scale = softmax_scale
        ctx.HEAD_DIM = Q.shape[-1]
        ctx.causal = causal

        return O
    
    @staticmethod
    def backward(ctx, dO):
        Q, K, V, O, M = ctx.saved_tensors

        assert dO.is_contiguous()
        assert Q.stride() == K.stride() == V.stride() == Q.stride() == dO.stride()

        dQ = torch.empty_like(Q)
        dK = torch.empty_like(K)
        dV = torch.empty_like(V)

        BATCH_SIZE, NUM_HEADS, SEQ_LEN = Q.shape[:3]
        NUM_WARPS, NUM_STAGES = 4, 3
        BLOCK_SIZE_MICRO, BLOCK_SIZE_MACRO = 32, 128

        grid = (SEQ_LEN // BLOCK_SIZE_MACRO, BATCH_SIZE * NUM_HEADS)
        D = torch.empty_like(M)

        _attention_backward_preprocess[grid](
            O = O,
            dO = dO,
            D = D,
            SEQ_LEN = SEQ_LEN,
            BLOCK_SIZE_Q = BLOCK_SIZE_MACRO,
            HEAD_DIM = ctx.HEAD_DIM
        )

        grid = (SEQ_LEN // BLOCK_SIZE_MACRO, BATCH_SIZE * NUM_HEADS)

        stage = 3 if ctx.causal else 1

        _attention_backward_dk_dv[grid](
            Q = Q,
            K = K,
            V = V,
            softmax_scale = ctx.softmax_scale,
            dO = dO,
            dQ = dQ,
            dK = dK,
            dV = dV,
            M = M,
            D = D,
            stride_batch = Q.stride(0),
            stride_head = Q.stride(1),
            stride_seq = Q.stride(2),
            stride_dim = Q.stride(3),
            NUM_HEADS = NUM_HEADS,
            SEQ_LEN = SEQ_LEN,
            BLOCK_Q = BLOCK_SIZE_MICRO,
            BLOCK_KV = BLOCK_SIZE_MACRO,
            HEAD_DIM = ctx.HEAD_DIM,
            STAGE = stage,
            num_warps = NUM_WARPS,
            num_stages = NUM_STAGES
        )

        _attention_backward_dq[grid](
            Q = Q,
            K = K,
            V = V,
            softmax_scale = ctx.softmax_scale,
            dO = dO,
            dQ = dQ,
            dK = dK,
            dV = dV,
            M = M,
            D = D,
            stride_batch = Q.stride(0),
            stride_head = Q.stride(1),
            stride_seq = Q.stride(2),
            stride_dim = Q.stride(3),
            NUM_HEADS = NUM_HEADS,
            SEQ_LEN = SEQ_LEN,
            BLOCK_Q = BLOCK_SIZE_MACRO,
            BLOCK_KV = BLOCK_SIZE_MICRO,
            HEAD_DIM = ctx.HEAD_DIM,
            STAGE = stage,
            num_warps = NUM_WARPS,
            num_stages = NUM_STAGES
        )

        return dQ, dK, dV, None, None


def test_operation(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, causal, dtype = torch.float16):
    Q = (torch.empty((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype = dtype, device = 'cuda').normal_(mean = 0.0, std = 0.5).requires_grad_())
    K = (torch.empty((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype = dtype, device = 'cuda').normal_(mean = 0.0, std = 0.5).requires_grad_())
    V = (torch.empty((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype = dtype, device = 'cuda').normal_(mean = 0.0, std = 0.5).requires_grad_())
    
    softmax_scale = 1 / (HEAD_DIM**0.5)

    dO = torch.randn_like(Q)

    MASK = torch.tril(torch.ones((SEQ_LEN, SEQ_LEN), device = 'cuda'))
    P = torch.matmul(Q, K.transpose(2, 3)) * softmax_scale
    if causal:
        P[:, :, MASK == 0] = float('-inf')
    P = torch.softmax(P.float(), dim = -1).half()
    ref_O = torch.matmul(P, V)
    ref_O.backward(dO)
    ref_dV, V.grad = V.grad.clone(), None
    ref_dK, K.grad = K.grad.clone(), None
    ref_dQ, Q.grad = Q.grad.clone(), None

    triton_out = TritonAttention.apply(Q, K, V, causal, softmax_scale).half()
    triton_out.backward(dO)
    triton_dV, V.grad = V.grad.clone(), None
    triton_dK, K.grad = K.grad.clone(), None
    triton_dQ, Q.grad = Q.grad.clone(), None

    rtol = 0.0
    atol = 1e-2
    assert torch.allclose(ref_O, triton_out, rtol = rtol, atol = atol)
    assert torch.allclose(ref_dV, triton_dV, rtol = rtol, atol = atol)
    assert torch.allclose(ref_dK, triton_dK, rtol = rtol, atol = atol)
    assert torch.allclose(ref_dQ, triton_dQ, rtol = rtol, atol = atol)


if __name__ == "__main__":
    test_operation(BATCH_SIZE=4, NUM_HEADS=8, SEQ_LEN=512, HEAD_DIM=32, causal=True)
    test_operation(BATCH_SIZE=4, NUM_HEADS=8, SEQ_LEN=512, HEAD_DIM=32, causal=False)
    print("Test passed!")