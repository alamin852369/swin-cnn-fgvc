"""Class names for figures: the English names behind a dataset's class identifiers.

CUB-200-2011 identifies a class as `001.Black_footed_Albatross`: words joined by "_", the hyphens of
compound names and the apostrophes of possessive names dropped, and one name misspelt. The rules below
restore the written English name (Black-footed Albatross, Brewer's Blackbird, Arctic Tern). Classes keep
their identity: a class the dataset names by genus (Sayornis, Geococcyx) stays a genus.
"""

# Possessive names written without the apostrophe ("Brewer_Blackbird", "Forsters_Tern")
CUB_POSSESSIVE = {"Anna": "Anna", "Baird": "Baird", "Bewick": "Bewick", "Brandt": "Brandt", "Brewer": "Brewer",
                  "Clark": "Clark", "Forsters": "Forster", "Harris": "Harris", "Heermann": "Heermann",
                  "Henslow": "Henslow", "Le_Conte": "Le Conte", "Lincoln": "Lincoln", "Nelson": "Nelson",
                  "Scott": "Scott", "Swainson": "Swainson", "Wilson": "Wilson"}
# Names the general rule cannot restore
CUB_SPECIAL = {"Artic_Tern": "Arctic Tern",  # misspelt in the dataset
               "Chuck_will_Widow": "Chuck-will's-widow",
               "Gray_crowned_Rosy_Finch": "Gray-crowned Rosy-Finch",
               "Whip_poor_Will": "Whip-poor-will",
               "Western_Wood_Pewee": "Western Wood-Pewee"}


def _hyphenate(words):
    """In CUB names a lowercase word continues the word before it: Black footed -> Black-footed."""
    out = []
    for w in words:
        if out and w[:1].islower():
            out[-1] += "-" + w
        else:
            out.append(w)
    return " ".join(out)


def display_name(class_name, dataset=None):
    """Name to print for a class identifier; dataset is the key of fgvc_data.DATASETS."""
    base = class_name.split(".", 1)[-1] if class_name[:3].isdigit() else class_name
    if dataset != "cub":
        return base.replace("_", " ")
    if base in CUB_SPECIAL:
        return CUB_SPECIAL[base]
    for owner in sorted(CUB_POSSESSIVE, key=len, reverse=True):
        if base.startswith(owner + "_"):
            return f"{CUB_POSSESSIVE[owner]}'s " + _hyphenate(base[len(owner) + 1:].split("_"))
    return _hyphenate(base.split("_"))
