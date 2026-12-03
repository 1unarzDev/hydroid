// sfdrive: headless Stonefish driver for the hydroid T2 truth tier.
// SPDX-License-Identifier: GPL-3.0-or-later  (links the GPL-3.0 Stonefish library; it runs as a separate process
// behind a text pipe so that hydroid itself never links Stonefish, LIT_E §2g).
//
// Usage: sfdrive SCENARIO.scn [RATE_HZ]
// The scenario holds one <dynamic> body named "Vehicle" whose <actuator> children (thruster / rudder XML, as in the
// Stonefish docs, plus <origin>) are attached to it. Motion is locked to the horizontal plane (Bullet linear factor
// (1,1,0), angular factor (0,0,1)), matching hydroid's planar truth interface. All hydrodynamics (added mass, form
// drag, skin friction, fin lift) are Stonefish's own geometry-based computations.
//
// Protocol (one command per line on stdin, replies on stdout):
//   R x y psi u v r      reset: rebuild scenario (actuator states zero), set pose/body velocity of the origin frame
//   C cx cy              uniform current in the world (NED) frame
//   S k n c_1..c_{k*n}   k substeps of DT_SUB, substep j applies commands c[j*n:(j+1)*n] (setpoints, actuator order)
//                        reply: k lines "x y psi u v r a_1..a_n" (state after each substep; a = thrust [N] or angle)
//   I                    info line: mass, augmented mass, inertia, added mass/inertia, volume, actuator names
//   Q                    quit
#include <core/ConsoleSimulationApp.h>
#include <core/SimulationManager.h>
#include <core/ScenarioParser.h>
#include <entities/SolidEntity.h>
#include <entities/forcefields/Ocean.h>
#include <entities/forcefields/Uniform.h>
#include <actuators/LinkActuator.h>
#include <actuators/Thruster.h>
#include <actuators/Rudder.h>
#include <utils/SystemUtil.hpp>
#include <BulletDynamics/Dynamics/btRigidBody.h>

#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace sf;

static std::string g_scenario;
static double g_rate = 500.0;
static std::string g_datadir = "/";
static const double DT_SUB = 0.02;
static FILE* g_out = stdout;

class DriverManager;

class DriverParser : public ScenarioParser
{
public:
    DriverParser(SimulationManager* sm) : ScenarioParser(sm), mgr_(sm) {}
    std::vector<std::string> actNames;
protected:
    static bool Tf(tinyxml2::XMLElement* e, Transform& T)
    {
        const char* a = nullptr; const char* b = nullptr;
        double x = 0, y = 0, z = 0, r = 0, p = 0, w = 0;
        if(e->QueryStringAttribute("xyz", &a) == tinyxml2::XML_SUCCESS) std::sscanf(a, "%lf %lf %lf", &x, &y, &z);
        if(e->QueryStringAttribute("rpy", &b) == tinyxml2::XML_SUCCESS) std::sscanf(b, "%lf %lf %lf", &r, &p, &w);
        T = Transform(Quaternion(w, p, r), Vector3(x, y, z));
        return true;
    }
    bool ParseDynamic(tinyxml2::XMLElement* element) override
    {
        std::unique_ptr<SolidEntity> solid = ParseSolid(element);
        if(solid == nullptr) return false;
        tinyxml2::XMLElement* item;
        Transform trans;
        if((item = element->FirstChildElement("world_transform")) == nullptr || !Tf(item, trans))
            return false;
        item = element->FirstChildElement("actuator");
        while(item != nullptr)
        {
            auto act = ScenarioParser::ParseActuator(item, solid->GetName());
            if(act == nullptr) { std::fprintf(stderr, "sfdrive: bad actuator\n"); return false; }
            Transform origin;
            tinyxml2::XMLElement* o = item->FirstChildElement("origin");
            if(o == nullptr || !Tf(o, origin)) return false;
            static_cast<LinkActuator*>(act.get())->AttachToSolid(solid.get(), origin);
            actNames.push_back(act->GetName());
            mgr_->AddActuator(std::move(act));
            item = item->NextSiblingElement("actuator");
        }
        mgr_->AddSolidEntity(std::move(solid), trans);
        return true;
    }
private:
    SimulationManager* mgr_;
};

class DriverManager : public SimulationManager
{
public:
    DriverManager(double rate) : SimulationManager(rate, Solver::SI, CollisionFilter::EXCLUSIVE) {}
    std::vector<std::string> actNames;
    Uniform* current = nullptr;
    void BuildScenario() override
    {
        DriverParser parser(this);
        if(!parser.Parse(g_scenario))
        {
            for(auto& m : parser.GetLog()) std::fprintf(stderr, "sfdrive parse: %s\n", m.text.c_str());
            std::exit(2);
        }
        actNames = parser.actNames;
        SetFluidDynamicsPrescaler(1);   // recompute hydrodynamics every internal step (default: 50 Hz hold)
        Ocean* ocn = GetOcean();
        if(ocn != nullptr)
        {
            auto u = std::make_unique<Uniform>(Vector3(0, 0, 0));
            current = u.get();
            ocn->AddVelocityField(std::move(u));
            ocn->EnableVelocityFields();
        }
    }
};

class DriverApp : public ConsoleSimulationApp
{
public:
    DriverApp(std::unique_ptr<SimulationManager> sm) : ConsoleSimulationApp("sfdrive", g_datadir, std::move(sm)) {}
protected:
    DriverManager* M() { return static_cast<DriverManager*>(GetSimulationManager()); }
    SolidEntity* V() { return static_cast<SolidEntity*>(M()->GetEntity("Vehicle")); }
    Actuator* A(size_t i) { return M()->GetActuator(M()->actNames[i]); }

    void Lock()
    {
        btRigidBody* rb = V()->GetRigidBody();
        rb->setLinearFactor(btVector3(1, 1, 0));
        rb->setAngularFactor(btVector3(0, 0, 1));
        rb->setActivationState(DISABLE_DEACTIVATION);
        rb->setDamping(0, 0);
    }

    void SetState(double x, double y, double psi, double u, double v, double r)
    {
        SolidEntity* s = V();
        btRigidBody* rb = s->GetRigidBody();
        Transform To(Quaternion(psi, 0, 0), Vector3(x, y, depth_));
        Transform Tcg = To * s->GetCG2OTransform().inverse();
        rb->setCenterOfMassTransform(Tcg);
        rb->getMotionState()->setWorldTransform(Tcg);
        Vector3 vo = To.getBasis() * Vector3(u, v, 0);
        Vector3 w(0, 0, r);
        Vector3 vcg = vo + w.cross(Tcg.getOrigin() - To.getOrigin());
        rb->setLinearVelocity(vcg);
        rb->setAngularVelocity(w);
        rb->clearForces();
    }

    void Report()
    {
        SolidEntity* s = V();
        Transform To = s->GetOTransform();
        Transform Tcg = s->GetCgTransform();
        btRigidBody* rb = s->GetRigidBody();
        Vector3 w = rb->getAngularVelocity();
        Vector3 vo = rb->getLinearVelocity() + w.cross(To.getOrigin() - Tcg.getOrigin());
        Vector3 nb = To.getBasis().transpose() * vo;
        Matrix3 R = To.getBasis();
        double psi = std::atan2(R[1][0], R[0][0]);
        std::fprintf(g_out, "%.9g %.9g %.9g %.9g %.9g %.9g", (double)To.getOrigin().x(), (double)To.getOrigin().y(), psi,
                    (double)nb.x(), (double)nb.y(), (double)w.z());
        for(size_t i = 0; i < M()->actNames.size(); ++i)
        {
            Actuator* a = A(i);
            double val = 0;
            if(auto t = dynamic_cast<Thruster*>(a)) val = t->GetThrust();
            else if(auto rd = dynamic_cast<Rudder*>(a)) val = rd->GetAngle();
            std::fprintf(g_out, " %.9g", val);
        }
        std::fprintf(g_out, "\n");
    }

    void Rebuild()
    {
        M()->RestartScenario();
        M()->GetDynamicsWorld()->synchronizeMotionStates();
        M()->StartSimulation();
        Lock();
    }

    void Init() override
    {
        ConsoleSimulationApp::Init();
        Lock();
        SimulationApp::StartSimulation();
    }

    void LoopInternal() override
    {
        std::string line;
        if(!std::getline(std::cin, line)) { Quit(); return; }
        std::istringstream ss(line);
        char cmd = 0;
        ss >> cmd;
        if(cmd == 'Q') { Quit(); return; }
        if(cmd == 'R')
        {
            double x, y, psi, u, v, r;
            ss >> x >> y >> psi >> u >> v >> r;
            Rebuild();
            if(M()->current != nullptr) M()->current->SetVelocity(cur_);
            SetState(x, y, psi, u, v, r);
            Report();
        }
        else if(cmd == 'C')
        {
            double cx, cy;
            ss >> cx >> cy;
            cur_ = Vector3(cx, cy, 0);
            if(M()->current != nullptr) M()->current->SetVelocity(cur_);
            std::fprintf(g_out, "ok\n");
        }
        else if(cmd == 'S')
        {
            int k, n;
            ss >> k >> n;
            std::vector<double> c(k * n);
            for(auto& ci : c) ss >> ci;
            int nsub = (int)std::lround(DT_SUB * g_rate);
            double h = (double)(int)std::lround(1e6 / g_rate) / 1000000.0;
            for(int j = 0; j < k; ++j)
            {
                for(int i = 0; i < n && i < (int)M()->actNames.size(); ++i)
                {
                    Actuator* a = A(i);
                    if(auto t = dynamic_cast<Thruster*>(a)) t->SetSetpoint(c[j * n + i]);
                    else if(auto rd = dynamic_cast<Rudder*>(a)) rd->SetSetpoint(c[j * n + i]);
                }
                for(int q = 0; q < nsub; ++q) M()->StepSimulation(h);
                Report();
            }
        }
        else if(cmd == 'P')
        {
            // acceleration probe: set state (no rebuild; use zero-order actuators), apply setpoints, one internal
            // step h, reply "udot vdot rdot" = (nu(h) - nu(0)) / h in the body frame (O(h) accurate)
            double x, y, psi, u, v, r;
            ss >> x >> y >> psi >> u >> v >> r;
            int n; ss >> n;
            std::vector<double> c(n);
            for(auto& ci : c) ss >> ci;
            for(int i = 0; i < n && i < (int)M()->actNames.size(); ++i)
            {
                Actuator* a = A(i);
                if(auto t = dynamic_cast<Thruster*>(a)) t->SetSetpoint(c[i]);
                else if(auto rd = dynamic_cast<Rudder*>(a)) rd->SetSetpoint(c[i]);
            }
            double h = (double)(int)std::lround(1e6 / g_rate) / 1000000.0;
            SetState(x, y, psi, u, v, r);
            M()->StepSimulation(h);          // warm-up: broadphase pairs with the ocean ghost
            SetState(x, y, psi, u, v, r);
            M()->StepSimulation(h);
            SolidEntity* s = V();
            Transform To = s->GetOTransform();
            Transform Tcg = s->GetCgTransform();
            btRigidBody* rb = s->GetRigidBody();
            Vector3 w = rb->getAngularVelocity();
            Vector3 vo = rb->getLinearVelocity() + w.cross(To.getOrigin() - Tcg.getOrigin());
            Vector3 nb = To.getBasis().transpose() * vo;
            std::fprintf(g_out, "%.12g %.12g %.12g\n", ((double)nb.x() - u) / h, ((double)nb.y() - v) / h,
                         ((double)w.z() - r) / h);
        }
        else if(cmd == 'D')
        {
            for(size_t i = 0; i < M()->actNames.size(); ++i)
            {
                Actuator* a = A(i);
                if(auto t = dynamic_cast<Thruster*>(a))
                    std::fprintf(g_out, "%s thr sp %g om %g T %g; ", M()->actNames[i].c_str(), (double)t->GetSetpoint(), (double)t->GetOmega(), (double)t->GetThrust());
                else if(auto rd = dynamic_cast<Rudder*>(a))
                    std::fprintf(g_out, "%s rud sp %g ang %g; ", M()->actNames[i].c_str(), (double)rd->GetSetpoint(), (double)rd->GetAngle());
            }
            std::fprintf(g_out, "\n");
        }
        else if(cmd == 'I')
        {
            SolidEntity* s = V();
            Vector3 am = s->GetAddedMass(), ai = s->GetAddedInertia(), I = s->GetInertia();
            Transform cg2o = s->GetCG2OTransform();
            std::fprintf(g_out, "mass %.6g aug %.6g I %.6g %.6g %.6g addedM %.6g %.6g %.6g addedI %.6g %.6g %.6g vol %.6g "
                        "cg2o %.6g %.6g %.6g acts",
                        (double)s->GetMass(), (double)s->GetAugmentedMass(), (double)I.x(), (double)I.y(), (double)I.z(),
                        (double)am.x(), (double)am.y(), (double)am.z(), (double)ai.x(), (double)ai.y(), (double)ai.z(),
                        (double)s->GetVolume(), (double)cg2o.getOrigin().x(), (double)cg2o.getOrigin().y(),
                        (double)cg2o.getOrigin().z());
            for(auto& nm : M()->actNames) std::fprintf(g_out, " %s", nm.c_str());
            std::fprintf(g_out, "\n");
        }
        std::fflush(g_out);
    }
private:
    double depth_ = 5.0;   // keep the body fully submerged (planar lock holds z); surface vessels would set 0
    Vector3 cur_ = Vector3(0, 0, 0);
};

int main(int argc, const char* argv[])
{
    if(argc < 2) { std::fprintf(stderr, "usage: sfdrive SCENARIO [RATE]\n"); return 1; }
    g_scenario = argv[1];
    { auto p = g_scenario.find_last_of('/'); g_datadir = (p == std::string::npos) ? std::string("./") : g_scenario.substr(0, p + 1); }
    if(argc > 2) g_rate = std::atof(argv[2]);
    // silence Stonefish console chatter on stdout (protocol channel): redirect it to stderr
    int saved = dup(1);
    dup2(2, 1);
    g_out = fdopen(saved, "w");
    DriverApp app(std::make_unique<DriverManager>(g_rate));
    app.SetMaxPhysicsThreads(1);
    // Run: Init (build scenario), no autostart thread; Loop() drives LoopInternal until Quit.
    app.Run(false, false, DT_SUB);
    return 0;
}
