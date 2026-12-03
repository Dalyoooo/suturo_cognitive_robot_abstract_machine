"""
The real HSR welcomes two guests at the door of the kitchen lab: it waits until RoboKudo
sees a person at the door, drives up to them, introduces itself, learns their name and
favourite drink, asks them to follow, shows them a free seat on the sofa and finally
introduces the first guest to the second.

The robot talks through the conversation of
``cramspeech/demo/human_robot_interaction/demo.py``, listening on the default microphone
of this computer. It finds the guests with RoboKudo's ``human_detection`` analysis engine
and the free seats with ``seat_place_occupancy``; this demo starts whichever one it needs
on this computer, since RoboKudo answers on one query action only.

Before running, in their own terminals with ROS and the robot's workspace sourced:

1. the HSR's ROS stack, localized in the kitchen lab's map, with its head camera;
2. Giskard for the HSR::

       python -m giskardpy.middleware.ros2.scripts.iai_robots.hsr.hsr_velocity

Then put the robot anywhere in the kitchen lab and run this file, for example with
PyCharm's Run button. ``--voice`` chooses how the robot speaks, as in the conversation
demo; the HSR's speech engine needs ``source ~/hsr_core/install/setup.bash``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from types import ModuleType

import numpy
from coraplex.demonstrations import RobotDemonstration
from coraplex.perception import RoboKudoQuery, RoboKudoQueryTask
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor, RealRobotPlanExecutor
from coraplex.robot_plans.actions.core.misc import DetectSeatsAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
    NavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import RepeatUntil, Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.monitors import CountSeconds
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from krrood.exceptions import DataclassException
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from rclpy.context import Context
from robokudo.analysis_engine_process import AnalysisEngineProcess
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.predefined_maps.sofa_seats import SofaSeat
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Human,
    Sofa,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

# %% the conversation of the human-robot interaction demo


class DemoScript(PathEnumeration):
    """
    The scripts this demo builds on, which live in demo folders rather than packages.
    """

    HUMAN_ROBOT_INTERACTION = (
        Path(__file__).resolve().parents[3]
        / "cramspeech"
        / "demo"
        / "human_robot_interaction"
        / "demo.py"
    )
    """
    The human-robot interaction demo: the robot's voices, the conversation and how it
    learns a guest's name and favourite drink.
    """

    def load(self) -> ModuleType:
        """
        :return: The script as a module, loaded once and kept in :data:`sys.modules`.
        """
        module_name = f"{self._name_.lower()}_demo"
        if module_name in sys.modules:
            return sys.modules[module_name]
        specification = importlib.util.spec_from_file_location(module_name, self)
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        specification.loader.exec_module(module)
        return module


conversation = DemoScript.HUMAN_ROBOT_INTERACTION.load()


class ReceptionistSentence(StrEnum):
    """
    What the robot says besides the greeting and questions of the conversation, with
    format fields for what it fills in.
    """

    REPLY = (
        "Nice to meet you, {name}. Unfortunately I don't know what {favourite_drink} "
        "tastes like."
    )
    """
    The answer once the robot knows the guest's name and favourite drink.
    """

    FOLLOW_ME = "Please follow me, I will show you a free seat."
    """
    Said to a guest the robot is about to lead to a seat.
    """

    FREE_SEAT = "Please take a seat on the {side} of the sofa."
    """
    Shows a guest the free seat the robot looks at.
    """


# %% the perception


class PerceptionPipeline(StrEnum):
    """
    The RoboKudo analysis engines the demo asks, of which one runs at a time.
    """

    HUMAN_DETECTION = "human_detection"
    """
    Finds the people in view of the head camera.
    """

    SEAT_PLACE_OCCUPANCY = "seat_place_occupancy"
    """
    Tells which seat places of the sofa in view somebody sits on.
    """


# %% errors


@dataclass(kw_only=True)
class NoFreeSeat(DataclassException):
    """
    Raised when the robot scanned the sofa and somebody sits on every seat place.
    """

    def error_message(self) -> str:
        return "Somebody sits on every seat place of the sofa."

    def suggest_correction(self) -> str:
        return "Free a seat place of the sofa, or welcome fewer guests."


# %% the demonstration


@dataclass(kw_only=True)
class RealReceptionistDemonstration(RobotDemonstration):
    """
    The real HSR welcomes :attr:`guest_count` guests at the door of the kitchen lab and
    leads each to a free seat on the sofa; after the last guest it introduces the earlier
    guests to them.

    The motions run on Giskard, one statechart per stretch; the robot talks and switches
    RoboKudo's analysis engines in between, in this process.
    """

    interaction: conversation.HumanRobotInteraction
    """
    How the robot talks with the guests and remembers them.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot that welcomes the guests.
    """

    executor_type: type[PlanExecutor] = RealRobotPlanExecutor
    """
    Runs every statechart on Giskard, which drives the real robot.
    """

    ros_node_name: str = "hsr_receptionist_demo"
    """
    The name of the ROS node the demonstration runs as.
    """

    door_spot: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(x=0.5)
    )
    """
    Where a guest waits to be welcomed, in the frame of the kitchen lab: just inside the
    door in its south wall, between ``south_wall4`` and ``south_wall5``.
    """

    watching_distance: float = 2.0
    """
    How far in front of :attr:`door_spot` the robot's base waits for a guest, facing the
    door, in meters.
    """

    greeting_distance: float = 1.0
    """
    How far in front of a guest at the door the robot's base stops to talk with them, in
    meters.
    """

    body_height: float = 1.0
    """
    How high above the floor the robot looks to see a standing guest's whole body, in
    meters.
    """

    head_height: float = 1.6
    """
    How high above the floor the robot looks to see a standing guest's face, in meters.
    """

    scanning_distance: float = 1.5
    """
    How far in front of the front edge of the sofa the robot's base stands to scan it,
    in meters.
    """

    guest_waiting_time: float = 600.0
    """
    How long the robot looks for a guest at the door before giving up, in seconds.
    """

    shows_pipeline_views: bool = True
    """
    Whether RoboKudo opens its windows showing what its analysis engine sees.
    """

    running_pipeline: AnalysisEngineProcess | None = field(default=None, init=False)
    """
    The analysis engine running now, None before the first one started.
    """

    @property
    def guest_count(self) -> int:
        """
        :return: How many guests the robot welcomes, as :attr:`interaction` expects.
        """
        return self.interaction.guest_count

    # %% the scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The HSR, wherever it stands; only a simulated run places it.
        """
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, world: World) -> bool:
        return all(
            world.is_kinematic_structure_entity_in_world_by_name(seat.value)
            for seat in SofaSeat
        )

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            )
        ]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        :return: The first stretch of the welcome, finding a guest at the door; the
            others follow in :meth:`perform_plan`.
        """
        return self.statechart_finding_a_guest(context=context)

    # %% the welcome

    def perform_plan(self, world: World) -> None:
        """
        Welcome :attr:`guest_count` guests one after another: find each at the door,
        meet them, lead them to a free seat of the sofa and introduce the guests met
        before to them.

        :raises NoFreeSeat: When somebody sits on every seat place of the sofa.
        """
        for _ in range(self.guest_count):
            self.switch_pipeline(pipeline=PerceptionPipeline.HUMAN_DETECTION)
            self.execute_statechart(world, self.statechart_finding_a_guest)
            guest = self.meet_guest()
            self.switch_pipeline(pipeline=PerceptionPipeline.SEAT_PLACE_OCCUPANCY)
            self.execute_statechart(world, self.statechart_scanning_the_sofa)
            seat = self.free_seat(world=world)
            self.execute_statechart(
                world, partial(self.statechart_looking_at_the_seat, seat=seat)
            )
            self.show_seat(seat=seat)
            self.introduce_earlier_guests(new_guest=guest)

    def switch_pipeline(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Stop the analysis engine running now, if any, and start *pipeline*.
        """
        if self.running_pipeline is not None:
            self.running_pipeline.stop()
        self.running_pipeline = AnalysisEngineProcess(
            analysis_engine=pipeline, shows_views=self.shows_pipeline_views
        )
        self.running_pipeline.start()

    def meet_guest(self) -> conversation.Guest:
        """
        Greet the guest in front of the robot, learn their name and favourite drink,
        answer them and ask them to follow.

        :return: The guest with the name and favourite drink they told.
        :raises GuestNotUnderstood: When the guest does not tell both.
        """
        guest = self.interaction.meet_guest()
        self.interaction.conversation.say(
            sentences=[
                ReceptionistSentence.REPLY.format(
                    name=guest.name, favourite_drink=guest.favourite_drink
                ),
                ReceptionistSentence.FOLLOW_ME,
            ]
        )
        return guest

    def free_seat(self, *, world: World) -> SofaSeat:
        """
        :param world: The world after the sofa was scanned.
        :return: The first seat place of the sofa nobody was seen sitting on.
        :raises NoFreeSeat: When somebody sits on every seat place.
        """
        free_seats = SofaSeat.free_in(world)
        if not free_seats:
            raise NoFreeSeat()
        return free_seats[0]

    def show_seat(self, *, seat: SofaSeat) -> None:
        """
        Tell the guest to sit on *seat*, which the robot looks at.
        """
        self.interaction.conversation.say(
            sentences=[ReceptionistSentence.FREE_SEAT.format(side=seat.name.lower())]
        )

    def introduce_earlier_guests(self, *, new_guest: conversation.Guest) -> None:
        """
        Introduce every guest met before to *new_guest*, then remember *new_guest* among
        the guests met.
        """
        sentences = [
            conversation.InteractionSentence.EARLIER_GUEST_INTRODUCTION.format(
                new_guest_name=new_guest.name,
                earlier_guest_name=earlier_guest.name,
                favourite_drink=earlier_guest.favourite_drink,
            )
            for earlier_guest in self.interaction.guests
        ]
        if sentences:
            self.interaction.conversation.say(sentences=sentences)
        self.interaction.guests.append(new_guest)

    def tear_down(self) -> None:
        """
        Extend :meth:`~coraplex.demonstrations.RobotDemonstration.tear_down` by first
        stopping the analysis engine running now.
        """
        if self.running_pipeline is not None:
            self.running_pipeline.stop()
            self.running_pipeline = None
        super().tear_down()

    # %% the motions

    def statechart_finding_a_guest(self, context: StatechartContext) -> Statechart:
        """
        :return: Park the arm and lower the torso, drive :attr:`watching_distance` in
            front of the door, facing it, look at the door until RoboKudo sees a person
            there, then drive :attr:`greeting_distance` in front of them and look at
            their face.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        return self.statechart_doing(
            context=context,
            steps=[
                ParkArmsAction(arms=robot.all_arms),
                MoveTorsoAction(torso_state=TorsoState.LOW),
                NavigateAction(
                    planar_goal_pose=self.pose_facing_the_door(
                        world=world, distance=self.watching_distance
                    )
                ),
                LookAtAction(
                    look_target=self.point_at_the_door(
                        world=world, height=self.body_height
                    )
                ),
                RepeatUntil(
                    task=RoboKudoQueryTask(
                        query=RoboKudoQuery.from_semantic_annotation(
                            semantic_annotation=Human
                        )
                    ),
                    stop_retry_monitor=CountSeconds(seconds=self.guest_waiting_time),
                ),
                NavigateAction(
                    planar_goal_pose=self.pose_facing_the_door(
                        world=world, distance=self.greeting_distance
                    )
                ),
                LookAtAction(
                    look_target=self.point_at_the_door(
                        world=world, height=self.head_height
                    )
                ),
            ],
        )

    def statechart_scanning_the_sofa(self, context: StatechartContext) -> Statechart:
        """
        :return: Drive :attr:`scanning_distance` in front of the sofa, facing it, raise
            the torso and look for people on each of its seat places.
        """
        world = context.world
        return self.statechart_doing(
            context=context,
            steps=[
                NavigateAction(planar_goal_pose=self.sofa_scanning_pose(world=world)),
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                DetectSeatsAction(
                    look_targets=[
                        Pose.from_xyz_rpy(reference_frame=seat.region_in(world))
                        for seat in SofaSeat
                    ]
                ),
            ],
        )

    def statechart_looking_at_the_seat(
        self, context: StatechartContext, seat: SofaSeat
    ) -> Statechart:
        """
        :return: Turn to *seat* and look at it, showing it to the guest.
        """
        look_target = Pose.from_xyz_rpy(reference_frame=seat.region_in(context.world))
        return self.statechart_doing(
            context=context,
            steps=[
                FaceAtAction(look_target=look_target),
                LookAtAction(look_target=look_target),
            ],
        )

    def statechart_doing(
        self, *, context: StatechartContext, steps: list[StatechartNode]
    ) -> Statechart:
        """
        :return: A statechart doing *steps* one after another.
        """
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=steps))
        return statechart

    # %% where the robot goes

    def world_T_door_spot(self, *, world: World) -> HomogeneousTransformationMatrix:
        """
        :param world: The world holding the kitchen lab at :attr:`map_T_scene`.
        :return: :attr:`door_spot` in the frame of the world's root.
        """
        return (self.map_T_scene @ self.door_spot).copy_with_new_reference_frames(
            new_reference_frame=world.root, new_child_frame=None
        )

    def pose_facing_the_door(self, *, world: World, distance: float) -> Pose2D:
        """
        :param world: The world holding the kitchen lab.
        :param distance: How far in front of :attr:`door_spot` the base stands.
        :return: The base pose *distance* in front of :attr:`door_spot`, facing it.
        """
        world_T_pose = (
            self.world_T_door_spot(world=world)
            @ HomogeneousTransformationMatrix.from_xyz_rpy(x=distance, yaw=numpy.pi)
        ).pose
        return Pose2D.from_xy_yaw(
            x=world_T_pose.x,
            y=world_T_pose.y,
            yaw=world_T_pose.yaw,
            reference_frame=world.root,
        )

    def point_at_the_door(self, *, world: World, height: float) -> Pose:
        """
        :param world: The world holding the kitchen lab.
        :param height: How high above the floor to look.
        :return: The pose *height* above :attr:`door_spot`.
        """
        world_T_door_spot = self.world_T_door_spot(world=world)
        return Pose.from_xyz_rpy(
            x=world_T_door_spot.x,
            y=world_T_door_spot.y,
            z=world_T_door_spot.z + height,
            reference_frame=world.root,
        )

    def sofa_scanning_pose(self, *, world: World) -> Pose2D:
        """
        :param world: The world holding the kitchen lab.
        :return: The pose :attr:`scanning_distance` in front of the sofa's front edge,
            facing the sofa, in the frame of the world's root.
        """
        [sofa] = world.get_semantic_annotations_by_type(Sofa)
        sofa_front = (
            sofa.root.collision.as_bounding_box_collection_in_frame(sofa.root)
            .bounding_box()
            .min_x
        )
        world_T_scanning_pose = (
            sofa.root.global_transform
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=sofa_front - self.scanning_distance
            )
        ).pose
        return Pose2D.from_xy_yaw(
            x=world_T_scanning_pose.x,
            y=world_T_scanning_pose.y,
            yaw=world_T_scanning_pose.yaw,
            reference_frame=world.root,
        )


# %% running it


def main(
    voice_kind: str = "robot",
    executor_type: type[PlanExecutor] = RealRobotPlanExecutor,
    interaction: conversation.HumanRobotInteraction | None = None,
    questions_per_guest: int = 20,
) -> World:
    """
    Welcome the guests and print each with the seat they were shown.

    :param voice_kind: How the robot speaks, a value of the conversation demo's
        ``VoiceKind``.
    :param executor_type: The executor running the motions.
    :param interaction: How the robot talks with the guests, by default through
        *voice_kind* and this computer's microphone.
    :param questions_per_guest: How often the robot asks a guest who has not told their
        name and favourite drink yet before giving up; each question waits 15 s.
    :return: The world after the welcome.
    """
    with Context() as context:
        if interaction is None:
            interaction = conversation.HumanRobotInteractionDemo(
                voice_kind=conversation.VoiceKind(voice_kind), guest_count=2
            ).human_robot_interaction(context=context)
            interaction.question_count = questions_per_guest
        demonstration = RealReceptionistDemonstration(
            interaction=interaction, executor_type=executor_type
        )
        world = demonstration.run()
    for guest in demonstration.interaction.guests:
        print(f"Welcomed {guest.name}, who likes {guest.favourite_drink}.")
    return world


class ReceptionistOption(StrEnum):
    """
    The options of the command line.
    """

    VOICE = "--voice"
    """
    How the robot speaks: ``robot``, ``tts-text`` or ``loudspeaker``.
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="The real HSR welcomes two guests and shows each a free seat."
    )
    parser.add_argument(
        ReceptionistOption.VOICE,
        default=conversation.VoiceKind.ROBOT.value,
        choices=[voice_kind.value for voice_kind in conversation.VoiceKind],
    )
    main(voice_kind=parser.parse_args().voice)
