#include <stdio.h>
#include <math.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "zpic.h"
#include "particles.h" 
#include "current.h"

__global__ void myKernel(int *iter) {
	printf("iteration %d\n",*iter);
}

extern "C" void showIterNumber(int i) {
	int *di;
	cudaMalloc ((void**) &di, sizeof(int) );
	cudaMemcpy (di, &i, sizeof(int), cudaMemcpyHostToDevice);
	myKernel<<<1,1>>>(di);
	cudaFree ((void**) di );
}

__device__ int device_ltrim(float x) {
    return (int)floorf(x);
}


__device__ void dep_current_zamb_gpu(int ix0, int di, float x0, float dx,
                                     float qnx, float qvy, float qvz,
                                     float3* J) {
    typedef struct {
        float x0, x1, dx, qvy, qvz;
        int ix;
    } t_vp;

    t_vp vp[2]; 
    int vnp = 1;

    vp[0].x0 = x0;
    vp[0].dx = dx;
    vp[0].x1 = x0 + dx;
    vp[0].qvy = qvy * 0.5f;
    vp[0].qvz = qvz * 0.5f;
    vp[0].ix = ix0;

    if (di != 0) {
        int ib = (di == 1);
        float delta = (x0 + dx - (float)ib) / dx;
        vp[1].x0 = 1.0f - (float)ib;
        vp[1].x1 = (x0 + dx) - (float)di;
        vp[1].dx = dx * delta;
        vp[1].ix = ix0 + di;
        vp[1].qvy = vp[0].qvy * delta;
        vp[1].qvz = vp[0].qvz * delta;
        vp[0].x1 = (float)ib;
        vp[0].dx *= (1.0f - delta);
        vp[0].qvy *= (1.0f - delta);
        vp[0].qvz *= (1.0f - delta);
        vnp = 2;
    }

    for (int k = 0; k < vnp; k++) {
        float S0x0 = 1.0f - vp[k].x0;
        float S0x1 = vp[k].x0;
        float S1x0 = 1.0f - vp[k].x1;
        float S1x1 = vp[k].x1;
        int base_idx = vp[k].ix;
        float weight0 = (S0x0 + S1x0 + (S0x0 - S1x0) * 0.5f);
        float weight1 = (S0x1 + S1x1 + (S0x1 - S1x1) * 0.5f);

        atomicAdd(&(J[base_idx].x), qnx * vp[k].dx);
        atomicAdd(&(J[base_idx].y), vp[k].qvy * weight0);
        atomicAdd(&(J[base_idx + 1].y), vp[k].qvy * weight1);
        atomicAdd(&(J[base_idx].z), vp[k].qvz * weight0);
        atomicAdd(&(J[base_idx + 1].z), vp[k].qvz * weight1);
    }
}

// KERNEL PRINCIPAL
__global__ void spec_advance_cuda_kernel(t_part* particles, int np, float tem,
                                         float dt_dx, float qnx, int nx0, float3 *J_grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < np) {
        float3 Ep = {0.0f, 0.0f, 0.0f}; 
        float3 Bp = {0.0f, 0.0f, 0.0f};
        
        float ux = particles[i].ux;
        float uy = particles[i].uy;
        float uz = particles[i].uz;

        float etx = Ep.x * tem;
        float ety = Ep.y * tem;
        float etz = Ep.z * tem;

        float utx = ux + etx; 
        float uty = uy + ety; 
        float utz = uz + etz;

        float u2 = utx*utx + uty*uty + utz*utz;
        float g_factor = sqrtf(1.0f + u2);
        float gtem = tem / g_factor;

        float btx = Bp.x * gtem; 
        float bty = Bp.y * gtem; 
        float btz = Bp.z * gtem;
        float otsq = 2.0f / (1.0f + btx*btx + bty*bty + btz*btz);

        ux = utx + uty*btz - utz*bty;
        uy = uty + utz*btx - utx*btz;
        uz = utz + utx*bty - uty*btx;

        btx *= otsq; bty *= otsq; btz *= otsq;
        utx += uy*btz - uz*bty; 
        uty += uz*btx - ux*btz; 
        utz += ux*bty - uy*btx;

        ux = utx + etx; 
        uy = uty + ety; 
        uz = utz + etz;

        particles[i].ux = ux;
        particles[i].uy = uy;
        particles[i].uz = uz;

        float rg = 1.0f / sqrtf(1.0f + ux*ux + uy*uy + uz*uz);
        float dx = dt_dx * rg * ux;
        float x1 = particles[i].x + dx;
        int di = device_ltrim(x1);
        x1 -= (float)di;

        float qvy = qnx * uy * rg * (1.0f / dt_dx);
        float qvz = qnx * uz * rg * (1.0f / dt_dx);
        
        dep_current_zamb_gpu(particles[i].ix, di, particles[i].x, dx, qnx, qvy, qvz, J_grid);

        particles[i].x = x1;
        int new_ix = particles[i].ix + di;
        particles[i].ix = (new_ix < 0) ? (new_ix + nx0) : ((new_ix >= nx0) ? (new_ix - nx0) : new_ix);
    }
}

extern "C" void launch_spec_advance_cuda(t_species* spec, t_current* current) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (spec->np + threadsPerBlock - 1) / threadsPerBlock;
    float tem = 0.5f * spec->dt / spec->m_q;
    float dt_dx = spec->dt / spec->dx;
    float qnx = spec->q * spec->dx / spec->dt;

    spec_advance_cuda_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        spec->d_part, spec->np, tem, dt_dx, qnx, spec->nx, current->d_J
    );
    cudaDeviceSynchronize();
}

__global__ void current_update_gc_kernel(float3* J, int nx, int gc0, int gc1) {
    int i = threadIdx.x - gc0;
    if (i < gc1) {
        J[i].x += J[nx + i].x;
        J[i].y += J[nx + i].y;
        J[i].z += J[nx + i].z;
        J[nx + i] = J[i];
    }
}

extern "C" void launch_current_update_gc_cuda(t_current* current) {
    current_update_gc_kernel<<<1, current->gc[0] + current->gc[1]>>>(
        current->d_J, current->nx, current->gc[0], current->gc[1]
    );
}
