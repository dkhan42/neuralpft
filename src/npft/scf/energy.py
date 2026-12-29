def harris_foulkes_total(band_sum, hartree_energy, xc_energy, xc_pairing, ion_repulsion):
    """Input-density total, given components in Hartree in the physical potential gauge."""
    return band_sum - hartree_energy + xc_energy - xc_pairing + ion_repulsion
