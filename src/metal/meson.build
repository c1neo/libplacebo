metal_opt = get_option('metal')
metal_build = metal_opt.require(host_machine.system() == 'darwin',
    error_message: 'the Metal backend requires an Apple (darwin) host')
if metal_build.allowed() and not is_variable('spirv_cross_dep')
  error('the Metal backend requires the vendored SPIRV-Cross in 3rdparty/spirv-cross')
endif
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
  build_deps += dependency('appleframeworks',
    modules: ['Metal', 'Foundation', 'QuartzCore', 'CoreGraphics', 'MetalFX',
              'CoreVideo'])
  build_deps += spirv_cross_dep
endif
