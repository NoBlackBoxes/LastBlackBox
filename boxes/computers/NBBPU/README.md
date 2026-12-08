# computers : NBBPU
The No Black Box Processing Unit

## Overview
A custom CPU loosely based on the MOS 6502 (and the RISC-V/AVR ISAs)

## Requirements

```bash
# Navigate to this project and create its virtual environment
cd $HOME/NoBlackBoxes/LastBlackBox/boxes/computers/NBBPU
python -m venv .venv
source .venv/bin/activate

# Install python packages
pip install apio

# Install APIO packages
apio install system scons ice40 iverilog  # or just oss-cad-suite
apio drivers --serial-enable

# Add user to dialout (not sure for Upduino 3.0)
sudo usermod -a -G dialout $USER # Debian
sudo usermod -a -G uucp $USER # Arch

# Other dependencies
sudo pacman -S graphviz
# https://github.com/YosysHQ/yosys/blob/master/README.md#getting-started
```

## Instructions

All 16-bit instructions are of the format:

```
OpCode(0:3) regX(4:7) regY(8:11) regZ(12:15)
```

- PC: 16-bit unsigned (max 65K instructions)
- Data type: Signed 16-bit intergers (-32,768 to +32,767)
- Registers (16x16-bit): r0 to r15
 -- r0 is always 0
 -- r1 *should* always be the return adress from a jump

Name|OpCode|Description                          |Example  |
:--:|:----:|:-----------------------------------:|:-------:|
|***Arithmetic and Logic***                                |
ADD |0:0000|*addition: x + y => z*               |ADD x y z|
SUB |1:0001|*subtraction: x - y => z*            |SUB x y z|
AND |2:0010|*logical "and": x & y => z*          |AND x y z|
IOR |3:0011|*logical "inclusive or": x \| y => z*|IOR x y z|
XOR |4:0100|*logical "exclusive or": x ^ y => z* |XOR x y z|
SHR |5:0101|*shift x right by y-bits: x >> y = z*|SHR x y z|
SHL |6:0110|*shift x left by y-bits: x << y = z* |SHL x y z|
CMP |7:0111|*compare x to y: x >= y = z*         |CMP x y z|
|***Control Flow***                                        |
JMP |8:1000|*jump PC to x, store next PC in z*   |JMP x 0 z|
BRZ |9:1001|*branch to x if y == 0*              |BRZ x y 0| 
BRN |A:1010|*branch to x if y != 0*:             |BRN x y 0|
RES |B:1011|*reserved op code*                   |RES 0 0 0|
***Memory***                                               |
LOD |C:1100|*load data at address x into z*      |LOD x 0 z|
STR |D:1101|*store data in y at address x*       |STR x y 0|
SEL |E:1110|*set lower byte of z*                |SEL 8'b z|
SEU |F:1111|*set upper byte of z*                |SEU 8'b z|


### From GPT-4
| Name | OpCode | Description                                     | Example         |
|------|--------|-------------------------------------------------|-----------------|
| ADD  | 0000   | addition: x + y => z                            | ADD x y z       |
| SUB  | 0001   | subtraction: x - y => z                         | SUB x y z       |
| AND  | 0010   | logical "and": x & y => z                       | AND x y z       |
| IOR  | 0011   | logical "inclusive or": x \| y => z             | IOR x y z       |
| XOR  | 0100   | logical "exclusive or": x ^ y => z              | XOR x y z       |
| SHR  | 0101   | shift x right by y-bits: x >> y => z            | SHR x y z       |
| SHL  | 0110   | shift x left by y-bits: x << y => z             | SHL x y z       |
| CMP  | 0111   | compare: x > y result in z                      | CMP x y z       |
| JMP  | 1000   | jump to x, store next PC in y (if y != 0)       | JMP x y 0       |
| BRZ  | 1001   | branch to x if y == 0                           | BRZ x y 0       |
| BRN  | 1010   | branch to x if y != 0                           | BRN x y 0       |
| RET  | 1011   | return from subroutine, pop PC from stack       | RET 0 0 0       |
| LOD  | 1100   | load data at address x into z                   | LOD x 0 z       |
| STR  | 1101   | store data in y at address x                    | STR x y 0       |
| SEL  | 1110   | set lower byte of z with 8-bit immediate value  | SEL 8'b z       |
| SEU  | 1111   | set upper byte of z with 8-bit immediate value  | SEU 8'b z       |
