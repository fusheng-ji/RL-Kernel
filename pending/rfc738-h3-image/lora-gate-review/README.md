# #882 review: accuracy of h3-image-grad-v1 against an independent gradient

All on one B200 at `de4ce622e`.

- `toy.json` (`toy_explore.py`): two-block transformer with seeded weights of the released shapes. Strict `Grid(1, 1)` gradients against FP64 eager autograd of the Diffusers transformer (`h3_image_grad_reference`), per family and worst tensors; the FP64 reference against a central difference; a planted 5 % fault; FP32 against FP64.
- `released.json` (`released.py`): released weights, t2i_upscaled steps 0 and 4 and edit_two_refs step 0. Strict BF16 against an FP32 reference, for the captured inputs (`b200`) and for the same inputs with 1 % of `prompt_embeds` moved by one BF16 ulp (`pert`); `ref-pert-vs-ref-b200` is the change of the FP32 gradient itself.
- `by-block.json` (`released2.py`): t2i steps 0 and 4; strict BF16 and stock PyTorch BF16 autograd against FP32, per family and the LoRA error by block.
- `inputs-sha256.json`: SHA-256 of every captured input tensor (B200 capture and the 1-ulp copy).

Error = ||g - g_ref|| / ||g_ref||.
