# Legacy v1 benchmark (superseded)

These scripts reproduce the results of the earlier manuscript version (SynthAPI-Oracle v1), in which each
verification signal was **sampled** from a class-conditional distribution. They are kept only for provenance:
the revised article replaces this design with the mechanistic v2 simulator in `src/synthapi/`, because v1's
evaluation was partly circular (see the revision log, comment M1). Do not use v1 numbers for new claims.

Run: `python simulate_v1.py` (writes results.json and a seed-0 CSV in the working directory).
