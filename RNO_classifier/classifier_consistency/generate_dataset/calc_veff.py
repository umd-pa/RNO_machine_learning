from NuRadioMC.utilities.Veff import export, get_Veff_Aeff, get_Veff_Aeff_array
from NuRadioReco.utilities import units
import matplotlib.pyplot as plt
import numpy as np
import argparse

parser = argparse.ArgumentParser(description='Check NuRadioMC output')
parser.add_argument('--folder', type=str, default='results',
                    help='path to NuRadioMC simulation output folder')
parser.add_argument('--output_file', type=str, default='results/Veffs.json',
                    help='path to NuRadioMC simulation output folder')
args = parser.parse_args()

if __name__ == "__main__":
    folder = args.folder
    output_file = args.output_file

    data_Veff = get_Veff_Aeff(folder)

    (Veff_array, energies, energies_low, energies_high,
        zenith_bins, trigger_names) = get_Veff_Aeff_array(data_Veff)
 
    zenith_index = 0
    idx_rnog = trigger_names.tolist().index('rnog_phased_array_1.7Hz')
    # idx_rnog = trigger_names.tolist().index('rnog_logistic')
    idx_ml = trigger_names.tolist().index('tuned_threshold')
    # idx_ml = trigger_names.tolist().index('tuned_logistic')

    # Selecting the effective volumes
    Veffs_rnog = Veff_array[:, zenith_index, idx_rnog, 0]
    unc_Veffs_rnog = Veff_array[:, zenith_index, idx_rnog, 1]
    sum_weights_rnog = Veff_array[:, zenith_index, idx_rnog, 2]

    Veffs_ml = Veff_array[:, zenith_index, idx_ml, 0]
    unc_Veffs_ml = Veff_array[:, zenith_index, idx_ml, 1]
    sum_weights_ml = Veff_array[:, zenith_index, idx_ml, 2]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    # Top panel: effective volumes
    ax_top.errorbar(energies / units.eV, Veffs_rnog / units.km3, unc_Veffs_rnog / units.km3, marker='o', label="rnog")
    ax_top.errorbar(energies / units.eV, Veffs_ml / units.km3, unc_Veffs_ml / units.km3, marker='o', label="ml")
    print(energies / units.eV)
    print(Veffs_rnog / units.km3)
    ax_top.set_ylabel(r'Effective volume [km$^{3}$]')
    ax_top.set_yscale('log')
    ax_top.legend()

    print("------")
    print([round(float(x), 4) for x in energies / units.eV])
    print([round(float(x), 4) for x in Veffs_rnog / units.km3])
    print([round(float(x), 4) for x in unc_Veffs_rnog / units.km3])

    print([round(float(x), 4) for x in Veffs_ml / units.km3])
    print([round(float(x), 4) for x in unc_Veffs_ml / units.km3])


    # Bottom panel: ratio
    ratio = Veffs_ml / Veffs_rnog
    unc_ratio = ratio * np.sqrt((unc_Veffs_ml / Veffs_ml)**2 + (unc_Veffs_rnog / Veffs_rnog)**2)
    ax_bottom.errorbar(energies / units.eV, ratio, unc_ratio, marker='o', color='C2')
    ax_bottom.axhline(1, color='k', linestyle='--', alpha=0.5)
    ax_bottom.set_ylabel(r'ML / RNO-G')
    ax_bottom.set_xlabel('Neutrino energy [eV]')
    ax_bottom.set_xscale('log')
    ax_bottom.set_yscale('log')

    print([round(float(x), 4) for x in ratio])
    print([round(float(x), 4) for x in unc_ratio])

    fig.savefig('veff_vs_energy.png', dpi=300, bbox_inches='tight')

    """
    To end with, we can export the data to a human-readable json (or yaml) file.
    """
    export(output_file, data_Veff, export_format='json')