"""The 67 African languages of SALT-68, with names, families and groups.

Names, families and groups follow the dataset card of ``Sunbird/salt-68``.
The dataset's 68 languages are these 67 plus French, which is left out on
purpose: it is not an African language, and is more useful later as a second
pivot (French <-> xx) than as a target here. (Ikposo, ``kpo``, was in the
earlier SALT-69 release and has been withdrawn.)

Groups:

* ``salt31``: the 33 languages released in SALT-31 (31 Ugandan languages plus
  Ik and Lendu). Their 100 rows include 21 Uganda-specific sentences.
* ``new``: the 34 African languages added in SALT-68. Their 100 rows replace
  those 21 sentences with generic rewrites, so the two groups share 79 rows.

The group is reported per language for analysis; scores are not aggregated by it.
"""

from __future__ import annotations

PIVOT = "eng"
PIVOT_NAME = "English"

# code: (name used in the prompt, family, group)
LANGUAGES: dict[str, tuple[str, str, str]] = {
    # SALT-31 languages (33)
    "cgg": ("Rukiga", "Niger-Congo, Bantu", "salt31"),
    "gwr": ("Lugwere", "Niger-Congo, Bantu", "salt31"),
    "kin": ("Kinyarwanda", "Niger-Congo, Bantu", "salt31"),
    "koo": ("Rukonjo", "Niger-Congo, Bantu", "salt31"),
    "lsm": ("Samia", "Niger-Congo, Bantu", "salt31"),
    "lug": ("Luganda", "Niger-Congo, Bantu", "salt31"),
    "myx": ("Lumasaba", "Niger-Congo, Bantu", "salt31"),
    "nuj": ("Lunyole", "Niger-Congo, Bantu", "salt31"),
    "nyn": ("Runyankole", "Niger-Congo, Bantu", "salt31"),
    "nyo": ("Runyoro", "Niger-Congo, Bantu", "salt31"),
    "rub": ("Lugungu", "Niger-Congo, Bantu", "salt31"),
    "ruc": ("Ruruuli", "Niger-Congo, Bantu", "salt31"),
    "rwm": ("Kwamba", "Niger-Congo, Bantu", "salt31"),
    "swa": ("Swahili", "Niger-Congo, Bantu", "salt31"),
    "tlj": ("Lubwisi", "Niger-Congo, Bantu", "salt31"),
    "ttj": ("Rutooro", "Niger-Congo, Bantu", "salt31"),
    "xog": ("Lusoga", "Niger-Congo, Bantu", "salt31"),
    "ach": ("Acholi", "Nilotic", "salt31"),
    "adh": ("Dhopadhola", "Nilotic", "salt31"),
    "alz": ("Alur", "Nilotic", "salt31"),
    "bfa": ("Bari", "Nilotic", "salt31"),
    "kdi": ("Kumam", "Nilotic", "salt31"),
    "kdj": ("Karamojong", "Nilotic", "salt31"),
    "keo": ("Kakwa", "Nilotic", "salt31"),
    "kpz": ("Kupsabiny", "Nilotic", "salt31"),
    "laj": ("Lango", "Nilotic", "salt31"),
    "pok": ("Pokot", "Nilotic", "salt31"),
    "teo": ("Ateso", "Nilotic", "salt31"),
    "lgg": ("Lugbara", "Central Sudanic", "salt31"),
    "luc": ("Aringa", "Central Sudanic", "salt31"),
    "mhi": ("Ma'di", "Central Sudanic", "salt31"),
    "led": ("Lendu", "Central Sudanic", "salt31"),
    "ikx": ("Ik", "Kuliak", "salt31"),
    # New in SALT-68 (34 African languages with translations)
    "afr": ("Afrikaans", "Indo-European, Germanic", "new"),
    "aka": ("Akan", "Niger-Congo, Kwa", "new"),
    "amh": ("Amharic", "Afro-Asiatic, Semitic", "new"),
    "bam": ("Bambara", "Niger-Congo, Mande", "new"),
    "bem": ("Bemba", "Niger-Congo, Bantu", "new"),
    "ber": ("Berber", "Afro-Asiatic, Berber", "new"),
    "dag": ("Dagbani", "Niger-Congo, Gur", "new"),
    "dga": ("Dagaare", "Niger-Congo, Gur", "new"),
    "din": ("Dinka", "Nilotic", "new"),
    "ewe": ("Ewe", "Niger-Congo, Gbe", "new"),
    "ful": ("Fula", "Niger-Congo, Atlantic", "new"),
    "hau": ("Hausa", "Afro-Asiatic, Chadic", "new"),
    "ibo": ("Igbo", "Niger-Congo, Volta-Niger", "new"),
    "kab": ("Kabyle", "Afro-Asiatic, Berber", "new"),
    "kau": ("Kanuri", "Saharan", "new"),
    "kik": ("Kikuyu", "Niger-Congo, Bantu", "new"),
    "kln": ("Kalenjin", "Nilotic", "new"),
    "lin": ("Lingala", "Niger-Congo, Bantu", "new"),
    "luo": ("Dholuo", "Nilotic", "new"),
    "luy": ("Luhya", "Niger-Congo, Bantu", "new"),
    "mlg": ("Malagasy", "Austronesian", "new"),
    "nbl": ("Ndebele", "Niger-Congo, Bantu", "new"),
    "nya": ("Chichewa", "Niger-Congo, Bantu", "new"),
    "orm": ("Oromo", "Afro-Asiatic, Cushitic", "new"),
    "pcm": ("Nigerian Pidgin", "English-based creole", "new"),
    "run": ("Kirundi", "Niger-Congo, Bantu", "new"),
    "sna": ("Shona", "Niger-Congo, Bantu", "new"),
    "som": ("Somali", "Afro-Asiatic, Cushitic", "new"),
    "sot": ("Sesotho", "Niger-Congo, Bantu", "new"),
    "tsn": ("Setswana", "Niger-Congo, Bantu", "new"),
    "wol": ("Wolof", "Niger-Congo, Atlantic", "new"),
    "xho": ("isiXhosa", "Niger-Congo, Bantu", "new"),
    "yor": ("Yoruba", "Niger-Congo, Volta-Niger", "new"),
    "zul": ("isiZulu", "Niger-Congo, Bantu", "new"),
}


def name(code: str) -> str:
    return PIVOT_NAME if code == PIVOT else LANGUAGES[code][0]
