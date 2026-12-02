// State stores lab-to-body matrix columns already scaled by physical dimensions.
// Table coordinates are cycles per reference axial length. CUDA uses float32
// interpolation and float64 reductions for the conditional log likelihood.
__device__ float intensity(
    const float* table, int side, float pitch, const float* state, int tip,
    const float* q, int p
) {
    const float qx = q[3*p], qy = q[3*p+1], qz = q[3*p+2];
    float coord[3];
    for (int j = 0; j < 3; ++j) {
        coord[j] = (qx*state[j] + qy*state[3+j] + qz*state[6+j])/pitch + side/2;
    }
    const int x = (int)floorf(coord[0]), y = (int)floorf(coord[1]), z = (int)floorf(coord[2]);
    if (x < 0 || y < 0 || z < 0 || x >= side-1 || y >= side-1 || z >= side-1) {
        return nanf("");
    }
    const float u = coord[0]-x, v = coord[1]-y, w = coord[2]-z;
    const float* a = table + (((tip*side+x)*side+y)*side+z);
    const int plane = side*side;
    const float lo0 = a[0] + w*(a[1]-a[0]);
    const float lo1 = a[side] + w*(a[side+1]-a[side]);
    const float hi0 = a[plane] + w*(a[plane+1]-a[plane]);
    const float hi1 = a[plane+side] + w*(a[plane+side+1]-a[plane+side]);
    const float lo = lo0 + v*(lo1-lo0), hi = hi0 + v*(hi1-hi0);
    return lo + u*(hi-lo);
}

extern "C" __global__ void template_rates(
    const float* table, int side, float pitch, const float* states, const int* tips,
    const float* q, int pixels, float* rates
) {
    const int k = blockIdx.x;
    const float* state = states + 10*k;
    for (int p = threadIdx.x; p < pixels; p += blockDim.x) {
        rates[k*pixels+p] = intensity(table, side, pitch, state, tips[k], q, p) + state[9];
    }
}

extern "C" __global__ void score(
    const float* table, int side, float pitch, const float* states, const int* tips,
    const float* q, const float* exposure, int pixels, const float* data,
    const float* photons, const int* frames, double* output, double* totals
) {
    const int k = blockIdx.x, t = threadIdx.x;
    const float* state = states + 10*k;
    const int frame = frames[k];
    double norm = 0.0, logp = 0.0;
    for (int p = t; p < pixels; p += blockDim.x) {
        const float rate = intensity(table, side, pitch, state, tips[k], q, p) + state[9];
        norm += (double)(rate * exposure[p]);
        const float count = data[frame*pixels+p];
        if (count > 0) logp += (double)count * logf(rate);
    }
    __shared__ double shared_norm[128], shared_logp[128];
    shared_norm[t] = norm;
    shared_logp[t] = logp;
    __syncthreads();
    for (int offset = 64; offset > 0; offset /= 2) {
        if (t < offset) {
            shared_norm[t] += shared_norm[t+offset];
            shared_logp[t] += shared_logp[t+offset];
        }
        __syncthreads();
    }
    if (t == 0) {
        totals[k] = shared_norm[0];
        output[k] = shared_logp[0] - (double)photons[frame]*log(shared_norm[0]);
    }
}
