"""LIT-M1: text-to-audio by basic Euler flow matching + the LIT operator.

Mature parts: EnCodec (representation), CLAP2 (joint text/audio
embedding), FMA (streamed data).  The model itself is the most basic
flow matching: v = x1 - x0, pure Euler from pink noise to data.  The
LIT search operator chooses the Euler actions (velocity field + step
scale) to the t = 1 halt; the path is the program.
"""
