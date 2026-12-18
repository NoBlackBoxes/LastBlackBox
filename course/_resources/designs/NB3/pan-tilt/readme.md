## Pan-Tilt Subsystem

The NB3 Pan-tilt subsystem is constructed from two SG90 servos (TowerPro) and two 3D printed brackets.

![A render of the pan-tilt system](pan-tilt-onshape-render1.png)
![A render of the pan-tilt system mounted on the NB3](pan-tilt-onshape-render2.png)

### Assembly instructions

#### Stage 1 - pan

1. Mount the Top Plate to the NB3 above the Raspberry Pi if not already mounted.
1. Insert the first servo into the socket at the front of the Top Plate.
1. The servo comes with a selection of horns, two large screws, and one small screw. Take the double horn and use the two large screws to attach it to the Pan Bracket, using the screw holes furthest from the centre.
1. Mount the horn on the servo, and **gently** rotate the horn to check the range of motion. 
    > The horn should be pointing forwards (front of the robot) when the middle of its range. Detach and re-mount the horn until this is correct.
1. Secure the horn onto the servo using the small screw.

![Mounting the pan bracket](assembly_photo_1.png)

#### Stage 2 - tilt

1. Insert the second servo into the pan bracket. It should click in tightly.
1. Take a single horn, and attach it to the servo spline using a small screw.
    > This time, it should be pointing down slightly when at the **end of its range**.
1. Attach the tilt bracket to the horn using a large screw. Use the screw hole 2nd from the centre. The bracket should fit into the conical point on the other side of the pan bracket.
1. Gently insert the Pi Camera V2 into the slot on the front of the tilt bracket, with the ribbon connector pointing upwards. This means the camera is upside down - requires flipping it vertically in software.

![Mounting the tilt bracket](assembly_photo_2.png)

#### Arduino control

1. Connect the pan servo to the 3-pin connector at the rear of the NB3, for signal lB. Connect the tilt servo to rB on the opposite side. Use jumper wires to connect the arduino's pin D3 to lB and pin D4 to rB.

Use the arduino sketch `hindbrain-serial.ino` to control the pan-tilt system along with the left/right driving wheels.