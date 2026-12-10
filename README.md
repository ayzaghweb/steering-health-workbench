# Steering Health Workbench

Plant model, measurement chain and diagnosis for the hydraulic steering
health-monitoring study "From Microstrain to Diagnosis".

    pip install -r requirements.txt
    python -m core.analysis --out results   # model, chain, detection (5-10 min)
    python -m core.combined --res results   # combined-fault classes
    python -m core.bla results              # multisine, best linear approximation
    python -m core.friction_modes results   # compliance mode, sliding and stationary friction
    python -m core.twochamber results       # two-pressure models under three closures (16 min)
    python -m core.chain results            # SNR against measurement bandwidth
    python -m core.indices results          # H with reconstructed rack displacement
    python -m core.extra --res results      # sensitivity, step transient
    python -m core.figures --res results    # figures, warning margins
    python -m core.chain_diagram            # Fig. 1
    python -m core.write_tables             # LaTeX tables
    python app.py                           # local workbench on :5055

core/model.py       plant model (numba RK4, 20 kHz)
core/manoeuvres.py  prescribed steering inputs
core/indices.py     AR, H, phi, S, ER_oc, ER_ss (six indices)
core/bla.py         best linear approximation from a periodic odd multisine:
                    separates measurement noise from nonlinear distortion
core/chain.py       bridge, noise budget, quantisation, SNR against bandwidth
core/friction_modes.py  compliance mode with the friction slopes retained and
                    with sliding friction; perturbation test on the nonlinear model,
                    set against the linearisation at the perturbed state
core/twochamber.py  the plant with both chamber pressures as states, under three
                    closures of their common mode, against the single-pressure
                    model: waveforms, indices, compliance mode, tie-rod test and
                    the detection study (selected through STEERING_HYD)
core/analysis.py    every result of the paper
core/extra.py       sensitivity studies, the step transient (onset oscillation) and
                    the step effort ratio against the torque-channel bandwidth
core/latex.py       LaTeX tables
core/combined.py    identification with combined-fault classes (11 classes)
core/validation.py  rig validation: valve fit (V1), Kv fit (V2), model vs measurement (V3),
                    reduced pump flow by drive frequency (V4)
docs/measurement_sheet.html  printable sheet for the rig session

Rig validation (measured records only; every file is hashed into the output):

    python -m core.validation --selftest      # recovers known parameters, writes nothing
    python -m core.validation --valve V1.csv --dynamic V2.csv --compare parking=V3P.csv \
        --flow 1.0=V4_100_1.csv,V4_100_2.csv --flow 0.4=V4_040_1.csv,V4_040_2.csv
    python -m core.validation --predict       # V4 stand predictions, nominal parameters
    python -m core.validation --envelope      # what the column drive and the pump motor can reach

The second command writes results/validation.json and paper/tables/validation.tex;
the manuscript then includes Sec. 8.4 automatically (\ifvalidated). Revise the
abstract and conclusion by hand.

Licence: MIT (see LICENSE). Citation: CITATION.cff, .zenodo.json.
