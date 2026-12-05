package autograd

// OpSupport describes autograd support for an operation.
type OpSupport struct {
	Name        string
	VJP         bool
	JVP         bool
	Recompute   bool
	HigherOrder bool
	Notes       string
}

// SupportRegistry returns the built-in autograd support registry.
func SupportRegistry() []OpSupport {
	return []OpSupport{
		{Name: "add", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "broadcast binary"},
		{Name: "sub", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "broadcast binary"},
		{Name: "mul", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "broadcast binary"},
		{Name: "div", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "broadcast binary; IEEE-754 domain"},
		{Name: "neg", VJP: true, JVP: true, Recompute: true, HigherOrder: true},
		{Name: "exp", VJP: true, JVP: true, Recompute: true, HigherOrder: true},
		{Name: "log", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "IEEE-754 domain"},
		{Name: "sum", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "all-elements scalar"},
		{Name: "mean", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "all-elements scalar"},
		{Name: "matmul", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "rank-2"},
		{Name: "solve", VJP: true, JVP: true, Recompute: true, Notes: "square A, rank-1/2 rhs"},
		{Name: "relu", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "grad 0 at x<=0"},
		{Name: "abs", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "grad 0 at 0"},
		{Name: "sqrt", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "IEEE-754 domain"},
		{Name: "sigmoid", VJP: true, JVP: true, Recompute: true, HigherOrder: true},
		{Name: "tanh", VJP: true, JVP: true, Recompute: true, HigherOrder: true},
		{Name: "max", VJP: true, JVP: true, Recompute: true, Notes: "tie grad split 0.5/0.5"},
		{Name: "min", VJP: true, JVP: true, Recompute: true, Notes: "tie grad split 0.5/0.5"},
		{Name: "gt", VJP: true, JVP: true, Recompute: true, Notes: "comparison mask float 0/1, zero grad"},
		{Name: "lt", VJP: true, JVP: true, Recompute: true, Notes: "comparison mask float 0/1, zero grad"},
		{Name: "eq", VJP: true, JVP: true, Recompute: true, Notes: "comparison mask float 0/1, zero grad"},
		{Name: "sum_axis", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "axis/keepDims"},
		{Name: "sum_axes", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "axes/keepDims"},
		{Name: "mean_axis", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "axis/keepDims"},
		{Name: "mean_axes", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "axes/keepDims"},
		{Name: "concat", VJP: true, JVP: true, Recompute: true, Notes: "initial; gradcheck coverage limited"},
		{Name: "stack", VJP: true, JVP: true, Recompute: true, Notes: "initial; gradcheck coverage limited"},
		{Name: "split", VJP: true, JVP: true, Recompute: true, Notes: "initial; gradcheck coverage limited"},
		{Name: "where", VJP: true, JVP: true, Recompute: true, Notes: "initial; cond grad zero"},
		{Name: "gather", VJP: true, JVP: true, Recompute: true, Notes: "initial; index grad zero"},
		{Name: "scatter", VJP: true, JVP: true, Recompute: true, Notes: "initial; last-write-wins"},
		{Name: "reshape", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "shape op; registered via closure in method"},
		{Name: "view", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "shape op; registered via closure in method"},
		{Name: "transpose", VJP: true, JVP: true, Recompute: true, HigherOrder: true, Notes: "layout/shape op; closure"},
		{Name: "cholesky", VJP: true, JVP: true, Recompute: true, Notes: "SPD A; symmetrized gradient"},
		{Name: "eigen_values", VJP: true, JVP: true, Recompute: true, Notes: "symmetric A; simple eigenvalues"},
		{Name: "eigen_vectors", VJP: true, JVP: true, Recompute: true, Notes: "symmetric A; simple eigenvalues; sign gauge"},
		{Name: "least_squares", VJP: true, JVP: true, Recompute: true, Notes: "full column rank A"},
		{Name: "lu_l", VJP: true, JVP: true, Recompute: true, Notes: "square nonsingular A; P constant"},
		{Name: "lu_u", VJP: true, JVP: true, Recompute: true, Notes: "square nonsingular A; P constant"},
		{Name: "qr_q", VJP: true, JVP: true, Recompute: true, Notes: "m>=n; square nonsingular R"},
		{Name: "qr_r", VJP: true, JVP: true, Recompute: true, Notes: "m>=n; square nonsingular R"},
		{Name: "svd_u", VJP: true, JVP: true, Recompute: true, Notes: "m>=n; positive distinct singular values"},
		{Name: "svd_s", VJP: true, JVP: true, Recompute: true, Notes: "m>=n; sign-independent"},
		{Name: "svd_vt", VJP: true, JVP: true, Recompute: true, Notes: "m>=n; positive distinct singular values"},
	}
}
