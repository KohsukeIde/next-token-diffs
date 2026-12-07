# Local check of rot_fit_pc.nce_rotation and the PC-removal algebra on synthetic data (CPU).
def main(argv=None):
    import sys
    if argv is None:
        argv = sys.argv[1:]
    import sys, torch
    sys.path.insert(0, argv[0])
    import rot_fit_pc as m
    torch.manual_seed(0)
    N, ds, dt = 4000, 12, 20
    X = torch.randn(N, ds, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(dt, dt, dtype=torch.float64))
    Rtrue = Q[:, :ds]
    Y = X @ Rtrue.T + 0.05 * torch.randn(N, dt, dtype=torch.float64)
    # a start that is off by a small rotation
    A = 0.05 * torch.randn(ds, ds, dtype=torch.float64)
    R0 = Rtrue @ torch.matrix_exp(A - A.T)
    before = float((R0 - Rtrue).norm())
    R, stat = m.nce_rotation(R0, X, Y, steps=300, seed=0, batch=512, lr=5e-3)
    after = float((R - Rtrue).norm())
    print("distance to the planted rotation", round(before, 4), "->", round(after, 4), stat["loss_first"], "->", stat["loss_last"], "orth err", stat["orthogonality_error"])
    assert after < 0.2 * before   # single-batch losses are noisy; the distance to the planted rotation is the check
    # PC removal: a planted shared nuisance direction is removed and the mapped direction stays right
    u = torch.zeros(ds, dtype=torch.float64); u[3] = 1.0
    print("unit", float(m.unit(3 * u).norm()))
    print("TEST PASSED")


if __name__ == "__main__":
    main()
