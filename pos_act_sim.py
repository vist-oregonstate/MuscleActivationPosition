import opensim as osim
import numpy as np
import matplotlib.pyplot as plt

# simulation parameters
t1 = 10 # time at u1, theta_1
t2 = 10 # time at u2, theta_2
f_sample = 100
model_name = 'wrist'
muscle = 'FCU'
jnt_dof = 'flexion'

# inputs
theta_1 = 0
theta_2 = 15
u1 = 0.5

#---------------------------------------------------------------------------------------------
# initialize simulation env (wrist, FCU?)
#---------------------------------------------------------------------------------------------
model = osim.Model(f"osim_models/{model_name}.osim")
# model.setUseVisualizer(True)
for i in range(model.getForceSet().getSize()):
    model.getForceSet().get(i).setAppliesForce(model.initSystem(), False)
state = model.initSystem()

# select muscle
muscle_obj = model.getMuscles().get(muscle)



num_controls = model.getNumControls() # number of muscles (# muscle compartments)
num_states = model.getNumStateVariables() # number of state variables

# get state index for wrist flexion angle
print("\n\nState variables:")
for i in range(num_states):
    st_var = model.getStateVariableNames().get(i).split('/')
    if jnt_dof in st_var and 'value' in st_var:
        jnt_idx = i
        print(i, model.getStateVariableNames().get(i))

coord = model.updCoordinateSet().get(jnt_dof)

# get FCU state indices and print state names
st_idx = []
for i in range(jnt_idx, num_states):
    st_var = model.getStateVariableNames().get(i)
    if muscle in st_var:
        st_idx.append(i)
        print(i, st_var)

# find index for FCU
muscles = model.getMuscles()
print("\nMuscles:")
for i in range(num_controls):
    musc_i = muscles.get(i).getName()
    if muscle == musc_i:
        musc_idx = i
        print(i, musc_i)

act_multiplier = np.ones(num_controls) * (np.arange(num_controls) == musc_idx)

#---------------------------------------------------------------------------------------------
# get active and passive force-length curves
#---------------------------------------------------------------------------------------------
angles = np.array([theta_1, theta_2]) * np.pi / 180
frc_act_list = []
frc_pass_list = []
moment_arm_list = []
grav_torques = []



# run simulation to get moment arms, force-length curves
for th in angles:
    coord.setValue(state, th)
    model.equilibrateMuscles(state)
    model.realizeDynamics(state)

    # get force-length curves and moment arm
    frc_act_list.append(muscle_obj.getActiveForceLengthMultiplier(state))
    frc_pass_list.append(muscle_obj.getPassiveFiberForce(state))
    moment_arm_list.append(muscle_obj.computeMomentArm(state, coord))

    # TODO: get gravitational torque (current implementation just returns zero)
    # Compute generalized forces due to gravity alone
    matter = model.getMatterSubsystem()
    applied_mobility_forces = osim.Vector(state.getNU(), 0.0)
    # applied_body_forces = osim.VectorOfSpatialVec(model.getNumBodies(), osim.SpatialVec(osim.Vec3(0), osim.Vec3(0)))
    applied_body_forces = osim.VectorOfSpatialVec()
    known_udot = osim.Vector(state.getNU(), 0.0)
    known_lambda = osim.Vector()
    residual_mobility_forces = osim.Vector()

    matter.calcResidualForce(state, applied_mobility_forces, applied_body_forces, known_udot, known_lambda, residual_mobility_forces)

    tau_g = residual_mobility_forces.get(jnt_idx)

    print(f'Wrist gravitational torque (Nm) @ {th * 180 / np.pi:.1f}deg: {tau_g}')
    grav_torques.append(tau_g)

# save values as array
frc_len_act = np.array(frc_act_list)
frc_pass = np.array(frc_pass_list)
moment_arm = np.array(moment_arm_list)

# get F0 (maximum isometric force)
f0 = muscle_obj.getMaxIsometricForce()

# get change in gravitational torque
delta_tau_g = grav_torques[1] - grav_torques[0]

# compute A and B, then compute u2
a = (moment_arm[0] * frc_len_act[0]) / (moment_arm[1] * frc_len_act[1])
b = (moment_arm[0] * frc_pass[0] - moment_arm[1] * frc_pass[1] + delta_tau_g) / (moment_arm[1] * f0 * frc_len_act[1])
u2 = a * u1 + b
print(f'\nA = {a:.3f}, B = {b:.3f}')
print(f'activation 1: {u1:.3f}, activation 2: {u2:.3f}')

# TODO: run simulation and assess angle accuracy