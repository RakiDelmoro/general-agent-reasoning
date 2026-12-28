"""Isolated GAR perception research package (milestone P1).

Kept import-light so the scorer-side data collector can run under the gym worker
venv (which has numpy but no torch). Import encoders explicitly from
`perception.representations` inside the torch-enabled agent venv.
"""
