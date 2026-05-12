input_file = "people_0.ndjson"
output_file = "sample_50k.ndjson"

LIMIT = 50000

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for i, line in enumerate(infile):

        if i >= LIMIT:
            break

        outfile.write(line)

print("Extracted first 50k rows.")