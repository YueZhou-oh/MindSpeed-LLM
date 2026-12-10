import os
import time
from pathlib import Path

from mp_api.client import MPRester
from pymatgen.io.cif import CifWriter

os.environ["MP_API_KEY"] = "2MbJZOIGm2mO6z0XlWiw0fVYmjzTmJfT"


OUTPUT_DIR = Path("/dpc-zhouy/zhouy/CIF/MP")
BATCH_SIZE = 500

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

api_key = os.environ["MP_API_KEY"]

with MPRester(api_key) as mpr:
    # Lightweight first query: retrieve only all material IDs.
    id_docs = mpr.materials.summary.search(
        fields=["material_id"]
    )
    material_ids = [str(doc.material_id) for doc in id_docs]

    print(f"Found {len(material_ids):,} Materials Project entries")

    for start in range(0, len(material_ids), BATCH_SIZE):
        batch_ids = material_ids[start:start + BATCH_SIZE]

        docs = mpr.materials.summary.search(
            material_ids=batch_ids,
            fields=[
                "material_id",
                "structure",
            ],
            chunk_size=BATCH_SIZE,
        )

        for doc in docs:
            output_file = OUTPUT_DIR / f"{doc.material_id}.cif"

            # Allows the script to resume.
            if output_file.exists():
                continue

            CifWriter(doc.structure).write_file(output_file)

        print(
            f"Processed {min(start + BATCH_SIZE, len(material_ids)):,}"
            f"/{len(material_ids):,}"
        )

        # Be polite to the API.
        time.sleep(0.5)