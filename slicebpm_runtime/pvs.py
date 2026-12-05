"""Every PV the package may read: the eight sextupole-mover GUI setpoints and their pots. Nothing is written."""

GUI_PV = {"S1EL_x": "SIOC:SYS1:ML00:AO551", "S1EL_y": "SIOC:SYS1:ML00:AO556", "S2EL_x": "SIOC:SYS1:ML00:AO501",
          "S2EL_y": "SIOC:SYS1:ML00:AO506", "S2ER_x": "SIOC:SYS1:ML00:AO516", "S2ER_y": "SIOC:SYS1:ML00:AO521",
          "S1ER_x": "SIOC:SYS1:ML00:AO566", "S1ER_y": "SIOC:SYS1:ML00:AO571"}
# each mover's pot readback is its setpoint PV + 2 (the LVDT, + 1, can be off by mm; Sergei Kladov's tune_common.py)
POT_PV = {a: pv[:-3] + str(int(pv[-3:]) + 2) for a, pv in GUI_PV.items()}
