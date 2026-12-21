Speed up `wp.from_dlpack()` for tensors of Warp scalar types imported without a `dtype`, about 1.7x faster per call
for small CPU arrays.
