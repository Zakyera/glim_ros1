#!/usr/bin/env python3
"""Replay saved experiment odometry CSVs as ROS Odometry topics."""

import csv
import math
from pathlib import Path

import rospy
from nav_msgs.msg import Odometry


def _float(row, name, default=0.0):
    text = row.get(name, "")
    if text == "":
        return default
    return float(text)


def _int(row, name, default=0):
    text = row.get(name, "")
    if text == "":
        return default
    return int(float(text))


def _time_from_csv(row):
    stamp_text = row.get("field.header.stamp") or row.get("%time")
    if stamp_text is None or stamp_text == "":
        return rospy.Time(0)
    stamp = float(stamp_text)
    if stamp > 1.0e12:
        stamp *= 1.0e-9
    return rospy.Time.from_sec(stamp)


def _read_odometry_csv(path):
    messages = []
    with Path(path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            msg = Odometry()
            msg.header.seq = _int(row, "field.header.seq")
            msg.header.stamp = _time_from_csv(row)
            msg.header.frame_id = row.get("field.header.frame_id", "")
            msg.child_frame_id = row.get("field.child_frame_id", "")

            msg.pose.pose.position.x = _float(row, "field.pose.pose.position.x")
            msg.pose.pose.position.y = _float(row, "field.pose.pose.position.y")
            msg.pose.pose.position.z = _float(row, "field.pose.pose.position.z")
            msg.pose.pose.orientation.x = _float(row, "field.pose.pose.orientation.x")
            msg.pose.pose.orientation.y = _float(row, "field.pose.pose.orientation.y")
            msg.pose.pose.orientation.z = _float(row, "field.pose.pose.orientation.z")
            msg.pose.pose.orientation.w = _float(row, "field.pose.pose.orientation.w", 1.0)

            msg.twist.twist.linear.x = _float(row, "field.twist.twist.linear.x")
            msg.twist.twist.linear.y = _float(row, "field.twist.twist.linear.y")
            msg.twist.twist.linear.z = _float(row, "field.twist.twist.linear.z")
            msg.twist.twist.angular.x = _float(row, "field.twist.twist.angular.x")
            msg.twist.twist.angular.y = _float(row, "field.twist.twist.angular.y")
            msg.twist.twist.angular.z = _float(row, "field.twist.twist.angular.z")

            for i in range(36):
                msg.pose.covariance[i] = _float(row, f"field.pose.covariance{i}")
                msg.twist.covariance[i] = _float(row, f"field.twist.covariance{i}")

            stamp = msg.header.stamp.to_sec()
            if math.isfinite(stamp) and stamp > 0.0:
                messages.append((stamp, msg))

    messages.sort(key=lambda item: item[0])
    return messages


def main():
    rospy.init_node("artifact_odometry_replay")
    glim_csv = rospy.get_param("~glim_csv")
    kimera_csv = rospy.get_param("~kimera_csv")
    glim_topic = rospy.get_param("~glim_topic", "/artifact/glim/odometry")
    kimera_topic = rospy.get_param("~kimera_topic", "/artifact/kimera/odometry")
    rate_scale = float(rospy.get_param("~rate_scale", 1.0))
    start_delay_sec = float(rospy.get_param("~start_delay_sec", 0.5))

    if rate_scale <= 0.0 or not math.isfinite(rate_scale):
        rate_scale = 1.0

    streams = []
    for label, path, topic in (
        ("glim", glim_csv, glim_topic),
        ("kimera", kimera_csv, kimera_topic),
    ):
        messages = _read_odometry_csv(path)
        if not messages:
            raise RuntimeError(f"No odometry rows loaded for {label}: {path}")
        publisher = rospy.Publisher(topic, Odometry, queue_size=20)
        for stamp, msg in messages:
            streams.append((stamp, label, publisher, msg))
        rospy.loginfo(
            "Loaded %d %s odometry rows from %s for topic %s",
            len(messages),
            label,
            path,
            topic,
        )

    streams.sort(key=lambda item: item[0])
    if not streams:
        raise RuntimeError("No odometry messages to replay")

    rospy.sleep(start_delay_sec)
    previous_stamp = streams[0][0]
    published = 0
    for stamp, _label, publisher, msg in streams:
        if rospy.is_shutdown():
            break
        dt = max(0.0, stamp - previous_stamp) / rate_scale
        if dt > 0.0:
            rospy.sleep(dt)
        publisher.publish(msg)
        previous_stamp = stamp
        published += 1

    rospy.loginfo("Artifact odometry replay published %d messages", published)
    rospy.sleep(1.0)


if __name__ == "__main__":
    main()
