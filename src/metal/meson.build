components.set('metal', metal_build.allowed())

if metal_build.allowed()
  sources += [
    'metal/formats.m',
    'metal/gpu_tex.m',
    'metal/gpu_pass.m',
    'metal/gpu.m',
    'metal/metal.m',
    'metal/metal_fx.m',
    'metal/swapchain.m',
    'metal/tex_cache.m',
  ]
  build_deps += metal_fw_dep
  build_deps += spirv_cross_dep
endif
