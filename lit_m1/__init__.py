"""LIT-M1: one-shot text-conditioned audio by Euler flow + LIT search.

The mature parts: EnCodec (representation), CLAP2 (joint text/audio
embedding), FMA (data).  The original part: the Euler flow matching
equation is wrapped in the LIT search operator, which searches the
denoising strategy (guidance / step size / branch) at every Euler step.
"""
