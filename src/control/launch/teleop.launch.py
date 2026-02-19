from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    joystick_node = Node(
        package='control',
        executable='joystick',
        name='joystick',
        output='screen'
    )

    blueboat_node = Node(
        package='control',
        executable='server_sim_blueboat',
        name='server_sim_blueboat',
        output='screen'
    )

    pez_node = Node(
        package='control',
        executable='server_sim_pez',
        name='server_sim_pez',
        output='screen'
    )

    joy_node = Node(
        package='joy',
        executable='joy_node',
        name='joy_node',
        output='screen'
    )

    return LaunchDescription([
        joystick_node,
        blueboat_node,
        pez_node,
        joy_node
    ])
