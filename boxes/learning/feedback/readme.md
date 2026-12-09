# Learning : Feedback

This box is about **control using feedback**. We will attach a motion sensor to the robot so we can measure what it is *actually* doing, and correcting the motors until it does what we want.

Say we want to make the NB3 drive in a square:

1. drive forwards in a straight line,
2. turn 90 degrees to the right,
3. repeat four times.

The difficulty with "driving in a straight line" is that the two continuous-rotation servos that we we use for our wheels are never perfectly matched, so "both wheels forwards" almost never means "straight ahead" - the robot curves left or right. Similarly, "turn 90 degrees to the right" is impossible without knowing the exact speed of the motors. The only way to do these things accurately is to **measure** the motion and correct it. That is feedback.

## The hardware

- A **LSM6DSOX** 6-axis IMU (accelerometer + gyroscope) is connected to the Arduino Nano's I2C bus:
   - **SDA to A4, SCL to A5**, plus 3.3V and GND.
   - TODO: clarify Stemma QT wiring.
- The IMU is mounted flat on the robot, so its **Z axis points straight up**. That means the Z gyroscope measures how fast the robot is turning left or right - its *angular velocity*.

> **About the IMU:** The [Inertial Measurement Unit (IMU)](https://en.wikipedia.org/wiki/Inertial_measurement_unit) is a chip containing a 3-axis accelerometer and a 3-axis gyroscope. For an overview of how MEMS sensing works, see [this article](https://howtomechatronics.com/how-it-works/electrical-engineering/mems-accelerometer-gyrocope-magnetometer-arduino/).

> **About I2C:** this is a communication bus (wires) and a protocol for communication between a microcontroller (your Arduino Nano) and a peripheral (the IMU). If you are curious about I2C, check out [Adafruit's guide on the topic](https://learn.adafruit.com/working-with-i2c-devices/overview).
I2C commands are similar to our (char)(integer) command strings that we use with our RPi-Hindbrain communication, but generally more complicated. Assembling commands by hand is very tedious, so we will use an Arduino library provided by Adafruit specifically for the LSM6DSOX. This wraps up the I2c commands into developer-friendly functions.

## Files

Name|Description
:-------|:----------
`hindbrain_with_sensing.ino`|This is our hindbrain servo controller, extended to support a `?` command that reports the LSM6DSOX accelerometer and gyroscope.
`navigation.py`|Example Python script that drives the robot using gyro feedback. It reads a routine file and performs the moves in it. Run it with `--debug` to get a CSV trace instead of messages.
`routine.py`|Reads a routine file into a list of moves, and describes them for the console. It knows nothing about the robot, so it can be read - and tested - on its own.
`debug_log.py`|Writes the CSV trace that `--debug` produces, one row per gyro sample, wheel change and phase change. Nothing in the lesson depends on it; it is there so the run can be plotted.
`routine.txt`|The default routine: drive 3 s, turn 180, drive 3 s, turn 180 - an out-and-back that only works if the robot retraces its own track.
`routine_square.txt`|The same idea as a square: four drives of 2 s, each followed by a 90 degree right turn.
`plot_navigation.py`|Runs `navigation.py --debug` (passing `--routine` through), then plots the yaw angle and yaw rate against time with the drive/turn commands marked, so you can see (for example) whether the robot keeps rotating after a stop command.


---

## Part 1: How the wheels steer the robot

### A robot with two driven wheels

Our robot is a triangle. Two powered wheels sit at the left and right rear corners, and a passive castor wheel at the front point keeps it balanced.

```
                 ^
                 | forwards
              .-----.
             /       \
            /  castor \
           /     o     \
          /             \
         /               \
        /                 \
       o-------------------o
     LEFT                 RIGHT
     wheel                 wheel
       <-------- b -------->
```

Each driven wheel can be told to roll forwards or backwards at any speed. Let

- $v_L$ = speed of the left wheel,
- $v_R$ = speed of the right wheel,
- $b$ = distance between the wheels (the *wheelbase*).

### Same speed: straight line

If both wheels turn at the same speed, $v_L = v_R = v$, the robot moves straight forwards (or backwards) at speed $v$. It does not rotate at all.

### Different speeds: a curve

If the right wheel turns a little faster than the left, the right side of the robot travels further in the same time. The robot must therefore swing around to the left - it follows a circular arc.

Think of the robot as a rigid body rotating about some point on the line joining the wheels. The centre of the robot moves at the average of the two wheel speeds:

$$v = \frac{v_L + v_R}{2}$$

and the robot rotates with angular velocity:

$$\omega = \frac{v_R - v_L}{b}$$

(positive = turning left, negative = turning right). Two special cases make this concrete:

- **Spin on the spot:** $v_L = -v_R$. The average is zero, so the robot goes nowhere, but $\omega = 2v_R/b$ - it turns on the spot. This is how `navigation.py` makes a 90 degree turn.
- **Pivot around one wheel:** $v_L = 0$. The robot rotates around the stationary left wheel.

### Speed and turning are independent

The two equations above are the key to the whole folder. We can choose the **average** wheel speed and the **difference** independently:

$$v_L = v - \frac{\omega b}{2}, \qquad v_R = v + \frac{\omega b}{2}$$

So we can say "keep moving forwards at speed $v$, *and* turn at rate $\omega$" at the same time. In `navigation.py` this appears as:

```python
set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
```

`BASE_SPEED` sets the average (how fast we drive), and `turn` sets the difference (how fast we rotate). Changing `turn` never changes the average speed - it only steers. `set_wheel_speeds` takes care of the fact that the right servo is mounted in reverse, so a positive speed means "forwards" for both wheels.

### From numbers to servo commands

The servos are continuous-rotation, so a command is a *speed*, not a position:

- left wheel: `90` = stop, `180` = full speed forwards,
- right wheel: `90` = stop, `0` = full speed forwards (it is mounted in reverse).

That is why "forwards" is `set_wheels(180, 0)` and "spin right" is left forwards with right backwards.

---

## Part 2: Closing the loop with P control

### The problem with open loop

We could try to drive a square *without* sensors: "full speed for 2 seconds" and "spin right for 0.4 seconds". This is **open-loop** control - we command the motors and hope. It fails because:

- the two servos are not identical, so the robot curves;
- the battery voltage, the floor surface, and the castor wheel all change the motion;
- a timed spin has no idea how far the robot actually turned.

### Measure the error

The gyroscope measures angular velocity $\omega$ directly (in rad/s, around the vertical Z axis). We want to drive straight, so our **goal** is $\omega = 0$. The **error** is how far we are from the goal:

$$e = \omega_{goal} - \omega_{measured} = 0 - \omega_{measured}$$

### Proportional control

A **P controller** makes the correction proportional to the error:

$$u = K_p \, e$$

- If the robot is turning left ($\omega > 0$), the error is negative, so $u$ is negative: we speed up the left wheel and slow the right one, rotating the robot back to the right.
- If it is turning right, the correction pushes it left.
- The bigger the unwanted rotation, the bigger the correction. As the robot straightens, the correction shrinks to zero.

In `navigation.py`:

```python
steer = KP * (0.0 - yaw_rate)   # proportional correction
set_wheel_speeds(BASE_SPEED - steer, BASE_SPEED + steer)
```

This loop runs about 50 times per second. Each time it measures, computes the error, and nudges the wheels. That is a **feedback loop**.

### Choosing $K_p$

- **Too small:** the robot reacts lazily and keeps curving for a long time.
- **Too large:** the robot overcorrects, swings the other way, and weaves or oscillates.
- **Just right:** it settles quickly onto a straight line.

Start small and increase `KP` until it corrects promptly without oscillating.

`KP` is also the damping in a turn, and there it has a hard ceiling. The robot spins at about 2.9 rad/s at full steering, so `KP` much above `MAX_STEER / 2.9` - about 15 - lets the damping term alone flip the steering to full lock. The robot then starts braking with 60 degrees still to go, and shakes back and forth because the correction changes sign faster than the servos can follow. If a turn begins braking far too early, `KP` is too large.

### Why we also need $K_i$

A P controller always needs a standing error to produce a standing correction. Keeping two mismatched servos in a straight line takes a small, permanent difference between the wheel speeds, and with P alone the only way to get that difference is for the robot to keep rotating slowly. The drift never disappears, it only gets smaller as you raise $K_p$ - at the cost of a twitchy robot. The **integral** (I) term fixes this by adding up the error over time:

$$u = K_p\,e + K_i \sum e \, \Delta t$$

As soon as that sum has grown large enough to supply the correction on its own, the error can fall to zero and the robot really does drive straight. The sum is in radians, so it is easy to read: it is roughly the heading error the robot has been carrying, and $1/K_i$ sets how quickly that memory builds up.

Because the heading *is* the running sum of the rate, `navigation.py` never adds up a separate total - it uses the heading error directly, measured from the heading the move started on:

```python
remaining = target_heading - heading          # radians still to go
steer = KI * remaining - KP * yaw_rate
```

The second term damps the approach: `KP` times the measured rate holds the robot back as it arrives, so it settles onto the heading instead of sailing past it. Two practical details: every move sets a new `target_heading`, which is the same as clearing the sum, and the steering command is clamped (`MAX_STEER`), so a large error cannot demand a turn the servos have no hope of making.

Because the heading is that same sum of the rate, this line is *also* a PD controller on the heading - `KI` is its proportional term and `KP` its derivative. That is why you will not find a `KD` anywhere in the code: the derivative gain is called `KP`, because the names follow the rate framing that this section uses.

### The motor deadband

A continuous-rotation servo does nothing at all below a certain command - `MIN_STEER`, about 13 of the 90 units either side of stop. That leaves a gap the steering term cannot cover: `KI` times the remaining angle drops below the deadband while there are still a few degrees to go, so friction would stop the robot just short of the target and the move would never quite finish.

`navigation.py` closes the gap by pushing the command up to `MIN_STEER`, so the robot creeps the last few degrees. Two constants decide how that handover behaves, and both must sit *above* the yaw rate that a `MIN_STEER` creep sustains (about 0.25 rad/s):

- `STALL_RATE` - if the floor only engages after the robot has stopped, the last couple of degrees are lost to friction and then recovered with a single jolt from standstill. Set above the creep rate, it takes over while the robot is still rolling, and the move carries on smoothly.
- `SETTLE_RATE` - a turn can never finish while the floor is holding if this is below the creep rate, because the robot never gets slow enough to satisfy the exit test.

Raising `KI` shrinks the gap instead, because the steering term stays above the deadband until `MIN_STEER / KI` radians from the target. At `KI = 250` that is about 3 degrees, which is why the creep is barely noticeable.

### Turning exactly 90 degrees

For the turn we use the same sensor differently. Angular velocity is the rate of change of angle, so we add up (integrate) the gyro readings over time:

$$\theta = \sum \omega \, \Delta t$$

We spin on the spot, steering towards $\theta = -90^\circ$ ($-\pi/2$ radians; negative because a right turn is clockwise), and stop when the gyro says we are within a few degrees and no longer rotating. No more guessing with timers - the gyro tells us when we are there.

This is not a second controller. It is the **same steering command** with the average wheel speed set to zero, so the wheels run in opposite directions and the robot spins in place. That is why `navigation.py` has a single `move(seconds, radians)` function: `move(2, 0)` is a straight line, `move(0, -pi/2)` is a quarter turn on the spot, and `move(2, -pi/2)` is a corner taken as an arc.

### Two practical details

- **Gyro bias.** A real gyro does not read exactly zero when it is still; it has a small offset that also drifts with temperature. `calibrate_gyro()` measures this offset while the robot stands still, and we subtract it from every reading. Keep the robot still during calibration.
- **Mounting direction.** If the IMU is mounted upside down, "positive" means the opposite direction. Flip `GYRO_Z_SIGN` to `-1` if the robot turns the wrong way or the straight-line controller steers *into* the curve instead of out of it.

---

## Choreographing a routine

`navigation.py` has no square hard-coded in it. It reads a **routine file** and performs the moves in order, one instruction per line:

Instruction|Meaning
:----------|:-------
`drive 3`|drive forwards for 3 seconds, holding a straight heading
`left 90`|spin on the spot 90 degrees to the left
`right 90`|spin on the spot 90 degrees to the right
`move 2 90`|drive for 2 seconds while turning 90 degrees to the left (an arc)
`pause 1`|stand still for 1 second
`repeat 4` ... `end`|do the instructions in between four times

`drive`, `left` and `right` are shorthand for `move 3 0`, `move 0 90` and `move 0 -90`, so every instruction that moves the robot becomes one `move` with a duration and a heading change: a straight line is a move with no turn, and a spin on the spot is a move with no speed.

Blank lines are ignored, and so is anything after a `#`, so a routine can be commented like code:

```
# A square, then back to where we started
repeat 4
    right 90
    drive 2
end
```

Turn angles are in **degrees** and times are in **seconds**, because those are the units you would use to describe the move out loud; the script converts the angles to radians before it starts moving. A mistake in the file is reported with its line number and nothing is driven, so it is safe to experiment.

The robot already has two routines to look at: `routine.txt` (the default) drives out and back, which only works if the gyro feedback is really holding a straight line, and `routine_square.txt` drives a square. To run a routine of your own:

```bash
python navigation.py --routine my_routine.txt
```

---

## Running it

1. Install the Arduino libraries with the Library Manager: **Adafruit LSM6DSOX** (it will also ask for **Adafruit Unified Sensor** and **Adafruit BusIO**).
2. Wire the IMU: SDA to A4, SCL to A5, 3.3V and GND.
3. Upload `hindbrain_with_sensing.ino` to the Arduino Nano.
4. Open the Serial Monitor at 115200 baud and send `?`. You should get one line of six numbers, for example:

   ```
   0.1234,-0.0456,9.7812,0.0012,-0.0034,0.0007
   ```

   The last number is the Z gyro. Turn the robot by hand and watch it change sign.

5. On the Raspberry Pi, activate the LBB virtual environment (see the [virtual environment guide](../../../python/virtual_environments/README.md)) and run:

   ```bash
   python navigation.py
   ```

   Keep the robot still while it calibrates, then put it on the floor with room to move.

## Things to try

- Set `KI = 0`. Does the robot still drive in a straight line? (The damping term only reacts to how fast it is turning; nothing remembers the heading it should be on.)
- Set `KP = 0` and watch a turn. With no damping the robot arrives at the new heading with speed to spare and coasts past it. Put `KP` back and try a turn again.
- Increase `KI` until the robot overshoots and weaves, then halve it. What does the motion look like?
- Print `yaw_rate` and `steer` while driving. Watch the correction shrink as the robot straightens.
- Drive a bigger square by increasing the `drive` time in `routine_square.txt`. Does the turn still land at 90 degrees?
- Write a routine with arcs (`move 2 45`) and see whether the robot ends up where you expected.
- The gyro drifts over time. After a few runs, does the robot still drive straight? How could you measure and remove the drift?

