import torch
import torch.nn as nn
import torch.nn.functional as F
from pruning import get_pruning_mask
from solvers import solve_masked_least_squares


class MimicWrapper(nn.Module):
    def __init__(
        self,
        layer,
        criterion="l1",
        solver_type="l-bfgs",
        ratio=0.5,
        solver_device="cpu",
        empty_cuda_cache=True,
        ablation_student=False,
    ):
        super().__init__()
        self.layer = layer
        self.criterion = criterion
        self.solver_type = solver_type
        self.ratio = ratio
        self.is_mimicked = False
        self.ablation_student = ablation_student

        if solver_device == "cuda" and not torch.cuda.is_available():
            solver_device = "cpu"

        self.solver_device = torch.device(solver_device)
        self.empty_cuda_cache = empty_cuda_cache

    def forward(self, x):
        if self.is_mimicked:
            return self.layer(x)

        # Everything here is expected to be on CPU.
        cpu_device = self.layer.weight.device

        # 1. Separar teacher/student
        half_batch = x.size(0) // 2
        x_teacher = x[:half_batch]
        x_student = x[half_batch:]
        if self.ablation_student:
            x_student = x_teacher

        # 2. Teacher forward on CPU
        with torch.no_grad():
            z_teacher = self.layer(x_teacher)

        # 3. Poda One-Shot on CPU
        W_orig = self.layer.weight.detach()
        b_orig = self.layer.bias.detach() if self.layer.bias is not None else None

        M = get_pruning_mask(
            W_orig,
            criterion=self.criterion,
            ratio=self.ratio,
            inputs=x_teacher,
            layer=self.layer,
        )

        M = M.to(device=cpu_device)
        W_pruned = W_orig * M

        # 4. Preparación de datos on CPU
        if isinstance(self.layer, nn.Conv2d):
            X_unf = F.unfold(
                x_student,
                kernel_size=self.layer.kernel_size,
                padding=self.layer.padding,
                stride=self.layer.stride,
                dilation=self.layer.dilation,
            )

            X_2d = X_unf.transpose(1, 2).reshape(-1, X_unf.size(1))

            Z_2d = (
                z_teacher
                .view(z_teacher.size(0), z_teacher.size(1), -1)
                .transpose(1, 2)
                .reshape(-1, z_teacher.size(1))
            )

            W_2d_init = W_pruned.view(W_pruned.size(0), -1)
            M_2d = M.view(M.size(0), -1)

            del X_unf

        elif isinstance(self.layer, nn.Linear):
            X_2d = x_student.reshape(-1, x_student.size(-1))
            Z_2d = z_teacher.reshape(-1, z_teacher.size(-1))
            W_2d_init = W_pruned
            M_2d = M

        else:
            raise TypeError(f"Unsupported layer type: {type(self.layer)}")

        # 5. Añadir bias si existe
        has_bias = b_orig is not None

        if has_bias:
            ones = torch.ones(
                X_2d.size(0),
                1,
                device=X_2d.device,
                dtype=X_2d.dtype,
            )

            X_2d_aug = torch.cat([X_2d, ones], dim=1)

            b_2d_init = b_orig.view(-1, 1)
            W_2d_init_aug = torch.cat([W_2d_init, b_2d_init], dim=1)

            bias_mask = torch.ones(
                M_2d.size(0),
                1,
                device=M_2d.device,
                dtype=M_2d.dtype,
            )

            M_2d_aug = torch.cat([M_2d, bias_mask], dim=1)

            del ones, b_2d_init, bias_mask
        else:
            X_2d_aug = X_2d
            W_2d_init_aug = W_2d_init
            M_2d_aug = M_2d

        # 6. Move only solver tensors to GPU
        X_solver = X_2d_aug.to(self.solver_device, non_blocking=True)
        Z_solver = Z_2d.to(self.solver_device, non_blocking=True)
        M_solver = M_2d_aug.to(self.solver_device, non_blocking=True)
        W_init_solver = W_2d_init_aug.to(self.solver_device, non_blocking=True)

        # Free CPU references that are no longer needed before solving
        del X_2d, Z_2d, W_2d_init, M_2d
        if has_bias:
            del X_2d_aug, W_2d_init_aug, M_2d_aug

        # Important: if your solver uses autograd, this allows it even if the
        # outer model forward is wrapped in torch.no_grad().
        with torch.enable_grad():
            W_sparse_2d_aug = solve_masked_least_squares(
                X_solver,
                Z_solver,
                mask=M_solver,
                init_weights=W_init_solver,
                solver_type=self.solver_type,
            )

        # 7. Move solved weights back to CPU
        W_sparse_2d_aug = W_sparse_2d_aug.detach().to(
            device=cpu_device,
            dtype=self.layer.weight.dtype,
        )

        # Free CUDA solver tensors immediately
        del X_solver, Z_solver, M_solver, W_init_solver

        if self.solver_device.type == "cuda" and self.empty_cuda_cache:
            torch.cuda.empty_cache()

        # 8. Reasignar pesos y bias on CPU
        with torch.no_grad():
            if has_bias:
                W_sparse_2d = W_sparse_2d_aug[:, :-1].contiguous()
                b_sparse = W_sparse_2d_aug[:, -1].contiguous()

                self.layer.weight.copy_(W_sparse_2d.view_as(self.layer.weight))
                self.layer.bias.copy_(b_sparse.view_as(self.layer.bias))

                del W_sparse_2d, b_sparse
            else:
                self.layer.weight.copy_(W_sparse_2d_aug.view_as(self.layer.weight))

        del W_sparse_2d_aug, W_pruned, M

        self.is_mimicked = True

        # 9. Student forward on CPU with adjusted layer
        with torch.no_grad():
            z_student = self.layer(x_student)

        return torch.cat([z_teacher, z_student], dim=0)
    
def apply_neural_mimicking(
    model,
    samples,
    criterion="l1",
    solver="l-bfgs",
    ratio=0.5,
    solver_device="cpu",
    return_to_original_device=True,
    empty_cuda_cache=True,
    ablation_student=False,
):
    """
    Runs the reconstruction forward on CPU and uses GPU only inside the solver.

    The model is temporarily moved to CPU.
    The samples are copied to CPU.
    Each MimicWrapper sends only the least-squares tensors to solver_device.
    """

    was_training = model.training

    try:
        first_param = next(model.parameters())
        original_device = first_param.device
    except StopIteration:
        original_device = torch.device("cpu")

    if solver_device == "cuda" and not torch.cuda.is_available():
        solver_device = "cpu"

    solver_device = torch.device(solver_device)

    # 1. Move model to CPU for forward/masking/statistics
    model.eval()
    model.to("cpu")

    # This helps release parameter memory from the CUDA caching allocator
    # after moving the model to CPU.
    if torch.cuda.is_available() and empty_cuda_cache:
        torch.cuda.empty_cache()

    # 2. Move samples to CPU.
    # Important: if the caller still holds a CUDA copy of samples, that memory
    # cannot be freed from inside this function.
    samples_cpu = samples.detach().to("cpu")

    # 3. Replace layers recursively
    def replace_layers(module, prefix=""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            # Avoid torchvision ViT attention blocks
            if isinstance(child, nn.MultiheadAttention) or name == "self_attention":
                continue

            if isinstance(child, (nn.Conv2d, nn.Linear)):
                setattr(
                    module,
                    name,
                    MimicWrapper(
                        child,
                        criterion=criterion,
                        solver_type=solver,
                        ratio=ratio,
                        solver_device=solver_device,
                        empty_cuda_cache=empty_cuda_cache,
                        ablation_student=ablation_student,
                    ),
                )
            else:
                replace_layers(child, full_name)

    replace_layers(model)

    # 4. Reconstruction forward on CPU.
    #
    # Do NOT use torch.inference_mode() here if your solver uses autograd.
    # torch.no_grad() is okay because the wrapper re-enables grad only
    # around the solver.
    with torch.no_grad():
        x_combined = torch.cat([samples_cpu, samples_cpu], dim=0)
        _ = model(x_combined)

    del x_combined, samples_cpu

    if torch.cuda.is_available() and empty_cuda_cache:
        torch.cuda.empty_cache()

    # 5. Restore original nn.Conv2d / nn.Linear modules
    def restore_layers(module):
        for name, child in list(module.named_children()):
            if isinstance(child, MimicWrapper):
                setattr(module, name, child.layer)
            else:
                restore_layers(child)

    restore_layers(model)

    # 6. Move model back if desired
    if return_to_original_device:
        model.to(original_device)

    if was_training:
        model.train()
    else:
        model.eval()

    return model