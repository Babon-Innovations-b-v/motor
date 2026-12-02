#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 20 21:43:21 2022

@author: hwang
"""

from myoconverter.optimization.utils.UtilsOpensim import getJointsControlledByMuscle, getCouplingJoints,\
        getAllIndependentCoordinates, getJointRanges_dict, getJointRanges_array, computeMomentArm,\
        getMuscleLengthList, getMuscleForceMaps, getMuscleProperties
from loguru import logger
import pickle
import numpy as np
import multiprocessing as mp
import opensim


# MOTOR: the work of getMomentArms (slices of each muscle's grid) and getMuscleForceMaps (one muscle each), run in a
# pool of processes, each with its own copy of the OpenSim model (a model cannot be shared between processes).
_worker_model = None


def _loadModel(path):
    """ MOTOR: a pool worker's own OpenSim model, from the model file. """
    global _worker_model
    _worker_model = opensim.Model(path)
    _worker_model.initSystem()


def evalNOf(joints, speedy):
    """ The number of evaluation points per coordinate for a group of coupled coordinates (MyoConverter's own). """
    if speedy:
        return {1: 25, 2: 7, 3: 4, 4: 3}.get(len(joints), 2)
    return {1: 25, 2: 11, 3: 7, 4: 5, 5: 4}.get(len(joints), 3)


# MOTOR: the coordinate evaluations one moment-arm job makes. A muscle's whole grid in one job made one muscle (a
# group of 9 coupled coordinates, 3^9 points) take 56 minutes while the other 63 cores sat idle (#21).
EVALUATIONS_PER_JOB = 2000


def momentArmSlice(muscle, joints, motion_range, evalN, start, stop):
    """ MOTOR: one muscle's moment arms at grid points start to stop of one group of its coordinates. """
    return computeMomentArm(_worker_model, _worker_model.getMuscles().get(muscle), joints, motion_range, evalN,
                            start, stop)


def momentArmJobs(osim_model, wrapping_coordinate, speedy):
    """ MOTOR: every muscle's coordinate groups cut into slices of its grid of at most EVALUATIONS_PER_JOB
    coordinate evaluations: (muscle, joints, motion range, evalN, start, stop), in muscle, group and grid order. """
    jobs = []
    for muscle, groups in wrapping_coordinate.items():
        for joints in groups:
            evalN = evalNOf(joints, speedy)
            motion_range = [getJointRanges_array(osim_model, joint) for joint in joints]
            points, step = evalN ** len(joints), max(1, EVALUATIONS_PER_JOB // len(joints))
            jobs += [(muscle, joints, motion_range, evalN, start, min(start + step, points))
                     for start in range(0, points, step)]
    return jobs


def momentArmsSaved(jobs, slices, save_path):
    """ MOTOR: each muscle's slices joined in grid order into MyoConverter's own record, saved as
    `<save_path>/<muscle>.pkl`. """
    records = {}
    for (muscle, joints, motion_range, evalN, start, _), moment_arms in zip(jobs, slices):
        record = records.setdefault(muscle, {'muscle_name': muscle, 'wrapping_coordinates': [],
                                             'osim_coordinate_ranges': [], 'osim_ma_data': [], 'evalN': []})
        if start == 0:
            record['wrapping_coordinates'].append(joints)
            record['osim_coordinate_ranges'].append(motion_range)
            record['osim_ma_data'].append(moment_arms)
            record['evalN'].append(evalN)
        else:
            record['osim_ma_data'][-1] = np.concatenate([record['osim_ma_data'][-1], moment_arms])
    for muscle, record in records.items():
        with open(save_path + '/' + muscle + '.pkl', 'wb') as muscle_file:
            pickle.dump(record, muscle_file)


def forceMapOf(muscle, wrapping_coordinates, save_path, speedy):
    """ One muscle's force map at full activation over its unique coordinates, saved as `<save_path>/<muscle>.pkl`. """
    logger.info(f"Muscle: {muscle}")
    osim_muscle = _worker_model.getMuscles().get(muscle)
    force_map = {'mtu_par_set': getMuscleProperties(osim_muscle)}
    motion_range, joints_uniq = [], []
    for joints in wrapping_coordinates:
        for joint in joints:
            if joint not in joints_uniq:
                joints_uniq.append(joint)
                motion_range.append(getJointRanges_array(_worker_model, joint))
    mtu_len_set, jit_list_set = getMuscleLengthList(_worker_model, osim_muscle, joints_uniq, motion_range, speedy)
    force_map['muscle_name'] = muscle
    force_map['mtu_length_osim'] = mtu_len_set
    force_map['jit_list_set'] = jit_list_set
    force_map['jit_uniq'] = joints_uniq
    force_map['jit_uniq_ranges'] = motion_range
    act_list = [1]  # only optimize when activation equal to 1
    force_map['act_list'] = act_list
    mtu_force_length, act_force_length, pas_force_length = \
        getMuscleForceMaps(_worker_model, osim_muscle, joints_uniq, jit_list_set, act_list)
    force_map['mtu_force_osim'] = mtu_force_length
    force_map['act_force_osim'] = act_force_length
    force_map['pas_force_osim'] = pas_force_length
    if save_path:
        with open(save_path + '/' + muscle + '.pkl', 'wb') as muscle_mf_file:
            pickle.dump(force_map, muscle_mf_file)


def pooled(work, osim_model, jobs):
    """ MOTOR: `work` for every job, in a pool of fresh processes (spawned, so none inherits the parent's OpenSim
    state), each loading the model from its file; the results in job order. """
    workers = max(1, min(len(jobs), mp.cpu_count()))
    with mp.get_context("spawn").Pool(workers, initializer=_loadModel,
                                       initargs=(osim_model.getInputFileName(),)) as pool:
        return pool.starmap(work, jobs, chunksize=1)
        

class OsimMuscleStates:
    """ A class to extract the muscle states (moment arms and force properites)
        of the given OpenSim model
     """
             
    def __init__(self, osim_model, muscle_list = None):
        """
        osim_model: loaded opensim model
        muscle_list: specified muscles whose states will be extracted. if None,
                     then all muscles inside the OsimModel will be calculated.
        """
        
        # initilize the input osim model as the global variables
        self.osim_model = osim_model
        if type(muscle_list) != list:
            self.muscle_list = [muscle_list]
        else:
            self.muscle_list = muscle_list

        # dictionary for storing calculated moment arms and force properties
        self.moment_arms = dict()
        self.force_properties = dict()
        
    def reset(self):
        # reset all calculated variables
        self.moment_arms = dict()
        self.force_properties = dict()
        
        
    # get the wrapping coordinate of the given muscle list
    def getWrapingCoords(self):
        """
        Extract the wrapping coordinates of the given muscle list. In addition,
        the coupling coordinates when calculating moment arms were extracted.
        
        For a given muscle list, outputs of this function is a dictionary:
            
            Keywords  ||  list of coordinates
            muscle 1: coordinate 1, coordinate 2
                      coordinate 3,
                      
            muscle 2: coordinate 1
                      coordinate 3, coordinate 4
                      coordinate 5, coordinate 6,
                      
            ...     
            
        """       

        logger.info("Extract the joints that muscle wrapped over from Osim model") 
        
        self.wrapping_coordinate = {}

        osim_muscles = self.osim_model.getMuscles()  # osim muscle class
            
        # go through a for loop of each muscle to extract the wrapped coordinates
        for i_muscle in self.muscle_list:
            
            # get wrapping coordiantes
            joints = getJointsControlledByMuscle(self.osim_model, osim_muscles.get(i_muscle))
            
            jointCP = getCouplingJoints(self.osim_model, osim_muscles.get(i_muscle), joints)
            
            # remove the duplicated coupling joints combinations
            wrap_list = [list(i) for i in {*[tuple(sorted(i)) for i in jointCP]}];
            
            # remove the sub coupling joints and only save the largest one.
            # Also make sure they always have the same order in every calculations.
            # A dirty fix right now, must have better ways to do this....
            i_wrap = 0
            while i_wrap < len(wrap_list):
                j_wrap = 0
                while j_wrap < len(wrap_list):
                    if i_wrap == j_wrap:
                        j_wrap = j_wrap + 1
                    else:
                        if all(elem in wrap_list[j_wrap] for elem in wrap_list[i_wrap]):
                            del wrap_list[i_wrap]
                            break
                        else:
                            j_wrap = j_wrap + 1
                else:
                    i_wrap = i_wrap + 1
                    
            self.wrapping_coordinate[i_muscle] = wrap_list
            
        return self.wrapping_coordinate
    
    # getting all coordinate ranges that wrapped by muscles
    def getCoordRanges(self):
        """
        Extract the motion ranges of given coordinates in an OpenSim model.
        
        Outputs of this function is a dictionary with the coordinate names as 
        keywords
        
               Keywords  ||   list
            
            coordinate 1:  [lower bound, upper bound]
            coordinate 2:  [lower bound, upper bound]
            coordinate 3:  [lower bound, upper bound]
            ...
        
        """

        logger.info("Extract joint motion range from Osim model")
        
        joint_names, DOF_Index = getAllIndependentCoordinates(self.osim_model)
        
        self.coordinate_range = getJointRanges_dict(self.osim_model, joint_names)
                    
        return self.coordinate_range

            
    def getMomentArms(self, save_path, speedy = False):
        """
        calcualte moment arms of a muscle at different coordinates it wrapped.

        Parameters
        ----------
        wrapping_coordinate : dictionary
            The dictionary that contains the muscles list and their
            wrapping coordinates. If not provide, will calculate from the above
            getWrapingCoord function.
            
        coordinate_range: dictionary
            The dictionary that contains the motion ranges of the
            joint lists that been wrapped by the muscles. if not provided,
            generate from the above getWrapingCoord function.

        save_path: string
            The path to save muscle-specific force map files, if not provided, not saving...
            
        speedy: boolean
            If True, select a lower number of particles, checking notes, iterations
            to speed up the optimization process.

        Returns
        -------
        self.moment_arms: dictionary
            The dictionary that contains the moment arms that were
            calculated from the opensim model with the given inputs
        """
        
        self.getWrapingCoords()  # generate wrapping coordiantes
        #  self.getCoordRanges()  # extract joint ranges

        logger.info("Calculate moment arms from Osim model")
            
        # MOTOR: slices of every muscle's grid side by side (OpenSim works one muscle at a time; 33 muscles took 33
        # minutes in one process)
        jobs = momentArmJobs(self.osim_model, self.wrapping_coordinate, speedy)
        slices = pooled(momentArmSlice, self.osim_model, jobs)
        if save_path:
            momentArmsSaved(jobs, slices, save_path)

    def getMuscleForceMaps(self, save_path, speedy = False):
    
        """get the muscle force maps from OpenSim models. 
        
        Parameters
        ----------
        
        save_path: string
            The path to save muscle-specific force map files, if not provided, not saving...
            
        speedy: boolean
            If True, select a lower number of particles, checking notes, iterations
            to speed up the optimization process.

        Returns (NONE)
        -------
        self.force_maps: dictionary
            The dictionary that contains the muscle force maps that were
            calculated from the opensim model with the given inputs
        """
        # TODO: set condition to avoid run this again.
        self.getWrapingCoords()

        logger.info("Calculate muscle force curves from Osim model")
            
        # MOTOR: each muscle in its own process, as the moment arms
        pooled(forceMapOf, self.osim_model,
               [(muscle, coordinates, save_path, speedy) for muscle, coordinates in self.wrapping_coordinate.items()])

        # return force_maps
    
