### Important points to consider:

- When OpenCL buffer is created with `CL_MEM_USE_HOST_PTR`, it needs a host data pointer which is used by OpenCL to store and retrieve data.
The `size` parameter for `clCreateBuffer` in this scenario should match with the exact host memory data size otherwise there will be segmentation fault while creating the buffer.

- Creating `static` object containing OpenCL buffers using wrapper class (like [Buffer](https://github.com/s-debadri/nntrainer/blob/main/nntrainer/opencl/opencl_buffer.h) in NNTrainer) should be avoided in header files. This will cause _static initialization order fiasco_ which might result in undefined behaviour. Which means buffers might not get created properly due to memory restrictions and fragmentation during static initializations.

- If host memory needs to be updated then use `clEnqueueUnmapMemObject` after updating host memory. This will give signal to the GPU to sync buffer with updated host data instead of using the cache. Keep in mind `clEnqueueUnmapMemObject` might work asynchronously. Hence, using `clEnqueueUnmapMemObject` before updating host memory may or may not update OpenCL buffer.

- Alternatively, `clEnqueueWriteBuffer` can be used to explicitly update OpenCL buffer.

### Following is an example of the above mentioned behaviour in NNTrainer

```cpp
void test_cl(float *matAdata, unsigned int dim1) {

  bool result = false;

  do {
    ClContext::SharedPtrClKernel test_kernel_ptr =
      cl_context_ref.registerClKernel(test_kernel_, "test_cl");
    if (!test_kernel_ptr) {
      break;
    }

    size_t dim1_size = sizeof(float) * dim1;

    opencl::Buffer inputA(cl_context_ref.context_inst_,
                          dim1_size, false, matAdata);


    result = inputA.WriteData(cl_context_ref.command_queue_inst_, matAdata);
    if (!result) {
      break;
    }

    result = test_kernel_ptr->SetKernelArguments(0, &inputA, sizeof(cl_mem));
    if (!result) {
      break;
    }

    const int work_groups_count[3] = {(int)dim1, 1, 1};
    const int work_group_size[3] = {32, 32, 1}; // test-value

    // first execution of kernel
    result = cl_context_ref.command_queue_inst_.DispatchCommand(
      test_kernel_ptr, work_groups_count, work_group_size);
    if (!result) {
      break;
    }

    // to avoid cache inconsistency
    matAdata = (float *)(inputA.MapBuffer(cl_context_ref.command_queue_inst_, 0,
                                          dim1_size, false));
   
    // update host memory
    for(int i=0;i<dim1;i++)
      matAdata[i] += 10;

    // signal GPU that host is done accessing memory
    result = inputA.UnMapBuffer(cl_context_ref.command_queue_inst_, matAdata);
    if (!result) {
      break;
    }
    
    // second execution of the same kernel with updated host memory synced with OpenCL buffer
    result = cl_context_ref.command_queue_inst_.DispatchCommand(
      test_kernel_ptr, work_groups_count, work_group_size);
    if (!result) {
      break;
    }

    // to avoid cache inconsistency
    matAdata = (float *)(inputA.MapBuffer(cl_context_ref.command_queue_inst_, 0,
                                          dim1_size, false));
    result = cl_context_ref.command_queue_inst_.DispatchCommand(
      test_kernel_ptr, work_groups_count, work_group_size);
    if (!result) {
      break;
    }

  } while (false);
}
```

