"""Fictional company name/ticker pools, one entry per parallel form.

Six sector archetypes from Protocol v1 section 4. Column N is used by form N+1,
so tickers never collide across the five parallel forms. Form 1 reuses the
original six fictitious companies from the pilot dataset (ReasoningChainFictitiousData).
"""

ARCHETYPES = [
    "ai_tech",
    "clean_energy",
    "biotech",
    "commodities",
    "logistics",
    "consumer_retail",
]

# archetype -> list of (ticker, company) tuples, index = form number - 1
NAME_POOL = {
    "ai_tech": [
        ("AETH", "Aether Dynamics"),
        ("QTLC", "Quantalace Systems"),
        ("NRLX", "Neuralix Compute"),
        ("VLTM", "Voltera Microsystems"),
        ("SYNK", "Synkora Labs"),
    ],
    "clean_energy": [
        ("SLRN", "Solaris Renewables"),
        ("HLGR", "Heliograph Energy"),
        ("WNDR", "Windrose Power"),
        ("GRNC", "Greencrest Utilities"),
        ("TIDL", "Tidewell Energy"),
    ],
    "biotech": [
        ("NVCP", "NovaCure Pharma"),
        ("ARGN", "Argenon Therapeutics"),
        ("CDXB", "Celadex Biosciences"),
        ("MVBL", "Miravail Biologics"),
        ("ONYP", "Onyx Path Medicines"),
    ],
    "commodities": [
        ("IRVC", "Ironvault Commodities"),
        ("CPOX", "Copperox Resources"),
        ("BSLT", "Basalt Minerals Group"),
        ("TERR", "Terravein Mining"),
        ("KRGO", "Kargo Metals"),
    ],
    "logistics": [
        ("CDLP", "Cedarpoint Logistics"),
        ("HRBF", "Harborline Freight"),
        ("TRSM", "Transomni Carriers"),
        ("LATT", "Lattice Supply Co"),
        ("PRTM", "Portsmith Intermodal"),
    ],
    "consumer_retail": [
        ("MRDR", "Meridian Retail"),
        ("SHWL", "Shopwell Brands"),
        ("URBG", "Urbanest Goods"),
        ("CSTA", "Castella Consumer"),
        ("MKTP", "Marketplein Stores"),
    ],
}

SECTOR_LABEL = {
    "ai_tech": "AI / tech infrastructure",
    "clean_energy": "clean energy",
    "biotech": "biotech (binary catalyst)",
    "commodities": "commodities",
    "logistics": "logistics / industrials",
    "consumer_retail": "consumer retail",
}
