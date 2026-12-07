"""Causal association for a single ball. Coordinates are in source pixels."""
import math


class BallTracker:
    def __init__(self, width, fps):
        self.scale = width / 1920 * 25 / fps
        self.timeout = max(2, round(.16 * fps))
        self.last = None
        self.velocity = (0., 0.)
        self.frame = -1

    def update(self, detections):
        # Each detection is (center_x, center_y, detector_confidence).
        self.frame += 1
        if self.last is not None and self.frame - self.last[0] > self.timeout:
            self.last = None
            self.velocity = (0., 0.)
        if not detections:
            return None
        if self.last is None:
            selected = max(detections, key=lambda d: d[2])
            if selected[2] < .10:
                return None
        else:
            n, point = self.last
            dt = self.frame - n
            predicted = tuple(x + dt*v for x,v in zip(point, self.velocity))
            radius = self.scale * (55 + 30*dt)
            nearby = [(d[2] - .30*math.dist(predicted,d[:2])/radius, d)
                      for d in detections if math.dist(predicted,d[:2]) <= radius]
            if not nearby:
                return None
            selected = max(nearby)[1]
            self.velocity = tuple(.5*v + .5*(x-old)/dt
                                  for x,old,v in zip(selected[:2],point,self.velocity))
        self.last = self.frame, selected[:2]
        return selected
