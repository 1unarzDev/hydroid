"""HydroGen v0: procedural marine vehicle generator with independent truth and prior coefficient chains.

    from hydroid_research.gen import grammar, coeffs
    d = grammar.generate("rov", 3)
    card = coeffs.vehicle_card(d)     # card["truth"|"prior"]["marine6"|"planar"], card["filters"]
"""
