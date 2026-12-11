import opensim as osim
import numpy as np
import matplotlib.pyplot as plt

# simulation parameters
t1 = 10 # time at u1, theta_1
t2 = 10 # time at u2, theta_2
f_sample = 100

# inputs
theta_1 = 0
theta_2 = 15
u1 = 0.25
muscle = 'FCU'
jnt_dof = 'flexion'

#---------------------------------------------------------------------------------------------
# initialize simulation env (wrist, FCU?)
#---------------------------------------------------------------------------------------------
model = osim.Model("osim_models/wrist.osim")
# model.setUseVisualizer(True)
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

#---------------------------------------------------------------------------------------------
# get active and passive force-length curves
#---------------------------------------------------------------------------------------------
angles = np.array([theta_1, theta_2]) * np.pi / 180
frc_act_list = []
frc_pass_list = []
moment_arm_list = []
grav_torques = []

# Access SimbodyMatterSubsystem and the model's GravityForce component
matter = model.getMatterSubsystem()
gravity_force = model.getGravityForce()

# Find the generalized speed (mobility) index for the target coordinate
# (In OpenSim, generalized forces/torques are indexed by mobility/speed index)
# mob_index = coord.getMobilizedBodyIndex()
# coord_u_index = matter.getMobilizedBody(mob_index).getFirstUIndex(state)

# pre-allocate vector for gravity forces
gen_grav_forces = osim.Vector()

# run simulation to get moment arms, force-length curves
for th in angles:
    coord.setValue(state, th)
    model.equilibrateMuscles(state)
    model.realizeDynamics(state)

    # get force-length curves and moment arm
    frc_act_list.append(muscle_obj.getActiveFiberForce(state)) # this is equal to F_0,i * F_l,i
    frc_pass_list.append(muscle_obj.getPassiveFiberForce(state))
    moment_arm_list.append(muscle_obj.computeMomentArm(state, coord))

    # TODO: get gravitational torque (current implementation crashes)
    # body_grav_forces = gravity_force.getBodyForces(state)
    # matter.multiplyBySystemJacobianTranspose(state, body_grav_forces, gen_grav_forces)
    # tau_grav_applied = gen_grav_forces.get(coord_u_index)
    # grav_torques.append(-tau_grav_applied)



# save values as array
frc_act = np.array(frc_act_list)
frc_pass = np.array(frc_pass_list)
moment_arm = np.array(moment_arm_list)

# TODO: compute A and B
# TODO: compute u2
# TODO: run simulation and assess angle accuracy