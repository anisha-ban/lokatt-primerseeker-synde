# To visualize where a given primer occurs in a raw signal

- Needs the following inputs:
    - path to fast5 file
    - read id
    - target primer
    - positions file

- `python extract_segment.py /home/ge73wor/Documents/Scripts/Lokatt/DNA-Concat/fast5_dataset/FAR64318_97d55db5_97.fast5 00048a0a-08af-41ef-bf9f-b6a26a8af897 TGCGGTAGATAAAGACGGTA resquiggled_positions_pass.dat`

- `python extract_segment.py /home/ge73wor/Documents/Scripts/Lokatt/DNA-Concat/fast5_dataset/FAR64318_97d55db5_97.fast5 00048a0a-08af-41ef-bf9f-b6a26a8af897 AGCAAACGGCACATGCTGAC resquiggled_positions_pass.dat`

- `python extract_segment.py /home/ge73wor/Documents/Scripts/Lokatt/DNA-Concat/fast5_dataset/FAR64318_97d55db5_97.fast5 01acf272-938f-4cc0-8940-125e4ec15962 TCGTGAATCCGCGCGTTTCT resquiggled_positions_fail.dat`


# To generate resquiggled_positions.dat file:

```bash
#Generate the bam file with the *move table* in it:
/lokatt/ont-guppy/bin/guppy_basecaller -i fast5_dataset/ -c /lokatt/ont-guppy/data/dna_r9.4.1_450bps_fast.cfg --moves_out --bam_out --save_path output/basecall/guppy/

#Generate the positions file using generate_positions.py:
python generate_positions.py ../output/basecall/guppy/pass/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > resquiggled_positions_pass.dat

python generate_positions.py ../output/basecall/guppy/fail/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > resquiggled_positions_fail.dat
```
