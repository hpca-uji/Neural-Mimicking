import torch
import torch.nn.functional as F

def solve_masked_least_squares(X, Z_target, mask, init_weights, solver_type='l-bfgs', max_iter=20):
    """
    Resuelve el problema de mínimos cuadrados: || X * (W*M)^T - Z_target ||_2^2
    X: [Batch*Tokens, In_features]
    Z_target: [Batch*Tokens, Out_features]
    mask, init_weights: [Out_features, In_features]
    """
    device = X.device
    W = init_weights.clone().detach().to(device)
    mask = mask.to(device)

    if solver_type == 'l-bfgs':
        W.requires_grad_(True)
        optimizer = torch.optim.LBFGS([W], lr=1.0, max_iter=max_iter, tolerance_grad=1e-3, line_search_fn="strong_wolfe")
        
        def closure():
            optimizer.zero_grad()
            # Enforzar máscara en forward
            pred = F.linear(X, W * mask)
            loss = F.mse_loss(pred, Z_target)
            loss.backward()
            # Enforzar gradientes nulos donde hay poda
            W.grad.data *= mask
            return loss
            
        optimizer.step(closure)
        return (W.data * mask).detach()

    elif solver_type == 'sgd':
        W.requires_grad_(True)
        optimizer = torch.optim.SGD([W], lr=0.01, momentum=0.9)
        for _ in range(max_iter * 5): # SGD necesita más iteraciones
            optimizer.zero_grad()
            pred = F.linear(X, W * mask)
            loss = F.mse_loss(pred, Z_target)
            loss.backward()
            W.grad.data *= mask
            optimizer.step()
        return (W.data * mask).detach()

    elif solver_type == 'svd':
        # Solución directa matricial por cada neurona (salida)
        W_solved = torch.zeros_like(W)
        for i in range(W.shape[0]):
            m_i = mask[i].bool()
            if not m_i.any(): continue
            X_sub = X[:, m_i]
            Z_sub = Z_target[:, i]
            # Pseudo-inversa vía SVD
            try:
                w_i = torch.linalg.lstsq(X_sub, Z_sub, driver='gelsd').solution
                W_solved[i, m_i] = w_i
            except RuntimeError:
                # Fallback si SVD no converge
                W_solved[i] = init_weights[i]
        return W_solved

    elif solver_type == 'rrqr':
        W_solved = torch.zeros_like(W)
        for i in range(W.shape[0]):
            m_i = mask[i].bool()
            if not m_i.any(): continue
            X_sub = X[:, m_i]
            Z_sub = Z_target[:, i]
            try:
                # torch.linalg.lstsq usa factorizaciones QR internamente con drivers como 'gelsy'
                w_i = torch.linalg.lstsq(X_sub, Z_sub, driver='gelsy').solution
                W_solved[i, m_i] = w_i
            except RuntimeError:
                W_solved[i] = init_weights[i]
        return W_solved

    else:
        raise ValueError(f"Solver no soportado: {solver_type}")