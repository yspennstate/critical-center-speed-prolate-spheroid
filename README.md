# The critical center speed for fixed-point search in a prolate spheroid

Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and
Engineering, The Hebrew University of Jerusalem.

Zenodo: https://doi.org/10.5281/zenodo.24750861

We study how many membership questions "is x in F(x)?" are needed to find a fixed point of a set-valued map F on a
prolate spheroid D in R^n, n >= 3, with one semi-axis a > 1 and the others 1. The values of F contain balls of radius
r = tau + eta, where tau is the largest inradius of a simplex in D, with centers moving at speed at most L, and the
values move at rate at most H in the Hausdorff metric. We find an explicit critical center speed L_c > 1. At L = L_c
and r = tau the number of questions is of order H^(n/(n+gamma)) with gamma = 2(n-1)/(3n-4), and we determine the
order for all small |eta|. Below L_c the order is H^(n/(n+1)), as in the ball, so the order jumps at L_c.

Contents

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `code/axial_frame.py`: builds the axial optimal frame of the spheroid from its vertices and checks the incentre,
  inradius, inward normals, the two frame identities of Section 3, the incentre velocity of the stopped-facet motion
  and the chart used there; then the statement on random simplices, by central differences. Output in
  `code/axial_frame.out`.
- `code/random_frames.py`: the check on random frames, output in `code/random_frames.out`.

The scripts need Python 3 and NumPy. They check formulas only; the proofs do not depend on them.
