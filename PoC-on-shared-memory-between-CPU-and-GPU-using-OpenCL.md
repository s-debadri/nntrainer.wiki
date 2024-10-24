# PoC on shared memory between CPU and GPU using OpenCL

## Flags used in `clCreateBuffer`

`CL_MEM_ALLOC_HOST_PTR`: This flag specifies that the application wants the OpenCL implementation to allocate memory from host accessible memory. OpenCL manages the memory creation and deletion.

`CL_MEM_USE_HOST_PTR`: It indicates that the application wants the OpenCL implementation to use memory referenced by `host_ptr` as the storage bits for the memory object. hence, requires `host_ptr` to be defined beforehand. OpenCL implementations are allowed to cache the contents pointed to by host_ptr in device memory. This cached copy can be used when kernels are executed on a device.

## Different ways to create buffer using different flags in SGEMV used in NNTrainer

### Using `CL_MEM_ALLOC_HOST_PTR` and `MapBuffer`

```cpp
void sgemv_cl(const float *matAdata, const float *vecXdata, float *vecYdata,
              unsigned int dim1, unsigned int dim2, unsigned int lda,
              RunLayerContext &context) {

  bool result = false;

  do {
    result = context.clCreateKernel(sgemv_cl_kernel_,
                                    context.LayerKernel::SGEMV, kernel_sgemv);
    if (!result) {
      break;
    }

    size_t dim1_size = sizeof(float) * dim1;
    size_t dim2_size = sizeof(float) * dim2;

    // clCreateBuffer is using CL_MEM_ALLOC_HOST_PTR
    opencl::Buffer inputA(context.context_inst_, dim1 * dim2 * sizeof(float),
                          true, nullptr);

    opencl::Buffer inputX(context.context_inst_, dim2_size, true, nullptr);

    opencl::Buffer inOutY(context.context_inst_, dim1_size, false, nullptr);

    cl_int err;
   
    // OpenCL creates memory on host side and returns a pointer that host can access
    float *matAdata_tmp = (float *)(inputA.MapBuffer(context.command_queue_inst_, 0, dim1 * dim2 * sizeof(float), false));
    float *vecXdata_tmp = (float *)(inputX.MapBuffer(context.command_queue_inst_, 0, dim2_size, false));
    float *vecYdata_tmp = (float *)(inOutY.MapBuffer(context.command_queue_inst_, 0, dim1_size, false));
    
    // Buffer created using MapBuffer creates buffer in host memory
    memcpy(matAdata_tmp, matAdata, dim1 * dim2 * sizeof(float)); 
    memcpy(vecXdata_tmp, vecXdata, dim2_size); 
    memcpy(vecYdata_tmp, vecYdata, dim1_size); 

    // UnMapBuffer required so that GPU can access the memory now
    result = inputA.UnMapBuffer(context.command_queue_inst_, matAdata_tmp);
    if (!result) {
      break;
    }

    result = inputX.UnMapBuffer(context.command_queue_inst_, vecXdata_tmp);
    if (!result) {
      break;
    }

    result = inOutY.UnMapBuffer(context.command_queue_inst_, vecYdata_tmp);
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(0, &inputA, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(1, &inputX, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(2, &inOutY, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(3, &dim2, sizeof(int));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(4, &lda, sizeof(int));
    if (!result) {
      break;
    }

    const int work_groups_count[3] = {(int)dim1, 1, 1};
    const int work_group_size[3] = {32, 32, 1}; // test-value

    result = context.command_queue_inst_.DispatchCommand(
      kernel_sgemv, work_groups_count, work_group_size);
    if (!result) {
      break;
    }
    
    // sync with GPU cache
    vecYdata_tmp = (float *)(inOutY.MapBuffer(context.command_queue_inst_, 0, dim1_size, false));
    memcpy(vecYdata, vecYdata_tmp, dim1_size); 
    result = inOutY.UnMapBuffer(context.command_queue_inst_, vecYdata_tmp);
    if (!result) {
      break;
    }

  } while (false);
}
```

### Using `CL_MEM_USE_HOST_PTR` and host side data pointer

```cpp
void sgemv_cl(const float *matAdata, const float *vecXdata, float *vecYdata,
              unsigned int dim1, unsigned int dim2, unsigned int lda,
              RunLayerContext &context) {

  bool result = false;

  do {
    result = context.clCreateKernel(sgemv_cl_kernel_,
                                    context.LayerKernel::SGEMV, kernel_sgemv);
    if (!result) {
      break;
    }

    size_t dim1_size = sizeof(float) * dim1;
    size_t dim2_size = sizeof(float) * dim2;

    float *matAdata_tmp = const_cast<float *>(matAdata);
    float *vecXdata_tmp = const_cast<float *>(vecXdata);
   
    // clCreateBuffer is using CL_MEM_USE_HOST_PTR which requires a data pointer
    opencl::Buffer inputA(context.context_inst_, dim1 * dim2 * sizeof(float),
                          true, matAdata_tmp);

    opencl::Buffer inputX(context.context_inst_, dim2_size, true, vecXdata_tmp);

    opencl::Buffer inOutY(context.context_inst_, dim1_size, false, vecYdata);

    result = kernel_sgemv.SetKernelArguments(0, &inputA, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(1, &inputX, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(2, &inOutY, sizeof(cl_mem));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(3, &dim2, sizeof(int));
    if (!result) {
      break;
    }

    result = kernel_sgemv.SetKernelArguments(4, &lda, sizeof(int));
    if (!result) {
      break;
    }

    const int work_groups_count[3] = {(int)dim1, 1, 1};
    const int work_group_size[3] = {32, 32, 1}; // test-value

    result = context.command_queue_inst_.DispatchCommand(
      kernel_sgemv, work_groups_count, work_group_size);
    if (!result) {
      break;
    }

    // to avoid cache inconsistency clEnqueueMapBuffer or clEnqueueReadBuffer should be used
    // ensures memory changes on the device side are flushed back to host memory
    result = inOutY.ReadData(context.command_queue_inst_, vecYdata);
    if (!result) {
      break;
    }

  } while (false);
}
```