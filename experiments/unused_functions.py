def colab_original(w, mask, samples, outputs=None, device="cpu"):
    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(samples[:, mask_col[:]])
        b = np.copy(samples[:, mask_col[:]==0])
        if b.size < 1:
            continue
        alpha = solve(a, b, device=device)
        index_j = 0
        for j in range(nrows):
            if not mask_col[j]:
                alpha_index = 0
                for k in range(nrows):
                    if mask_col[k]:
                        w[k, i] += alpha[alpha_index, index_j] * w[j, i]
                        alpha_index += 1

                index_j += 1
    return w.T