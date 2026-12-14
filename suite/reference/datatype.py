"""Standard integer descriptors (Ztt v0.6, section 2.4.2)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class IntegerType:
    width: int
    signed: bool
    saturating: bool
    rounding: str


def integer_type(value):
    aliases = {'i32': 0x40000020, 'u32': 0x20}
    if isinstance(value, str):
        value = aliases[value] if value in aliases else int(value, 0)
    if (type(value) is not int or value < 0 or value & ~0x780000ff
            or (value & 0xff) not in (4, 8, 16, 32, 64, 128)):
        raise ValueError('Expected a standard integer datatype descriptor')
    return IntegerType(value & 0xff, bool(value & (1 << 30)),
                       bool(value & (1 << 29)),
                       ('RNU', 'RNE', 'RDN', 'ROD')[(value >> 27) & 3])


def descriptor_bits(value):
    """Resolve the established probe aliases and explicit descriptor words."""
    aliases = {'i32': 0x40000020, 'u32': 0x20, 'f32': 0x20300120}
    if isinstance(value, str):
        return aliases[value] if value in aliases else int(value, 0)
    return value
