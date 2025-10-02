#!/bin/bash -ue
python3 /app/validation.py -i predictions.csv -com EuCanImage -c ECI_UC7_Class -e ECI_UC7_Class -p tool1 -g goldstandard_dir
