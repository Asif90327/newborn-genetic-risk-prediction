import csv

input_csv = "genetic_datasets/clinvar_clean.csv"
output_csv = "genetic_datasets/clinvar_encoded.csv"

# Base encoding dictionary
base_map = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3
}

positions = []

# ---------- First pass: collect positions ----------
with open(input_csv, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            positions.append(int(row["pos"]))
        except:
            continue

max_pos = max(positions)

# ---------- Second pass: encoding + normalization ----------
with open(input_csv, "r") as infile, open(output_csv, "w", newline="") as outfile:
    reader = csv.DictReader(infile)
    writer = csv.writer(outfile)

    bio_cols = [
        "CADD_score", "PhyloP", "PhastCons",
        "is_missense", "is_nonsense", "is_synonymous",
        "is_intronic", "is_exonic", "is_coding", "is_regulatory",
        "has_known_disease"
    ]
    
    writer.writerow(["chrom", "pos_norm", "ref_enc", "alt_enc", "label"] + bio_cols)

    for row in reader:

        # ✅ skip non-numeric chromosomes
        if row["chrom"] in ["X", "Y", "MT"]:
            continue

        try:
            chrom = int(row["chrom"])
            pos_norm = int(row["pos"]) / max_pos
        except:
            continue

        ref = base_map.get(row["ref"], -1)
        alt = base_map.get(row["alt"], -1)

        # skip complex variants
        if ref == -1 or alt == -1:
            continue

        label = int(row["label"])
        
        bio_vals = [float(row[c]) if c in ["CADD_score", "PhyloP", "PhastCons"] else int(row[c]) for c in bio_cols]

        writer.writerow([chrom, pos_norm, ref, alt, label] + bio_vals)

print("✅ Encoding and normalization completed successfully")
