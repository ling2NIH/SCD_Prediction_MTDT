// Keep the acknowledgement in the browser, including while the server is busy.
window.dash_clientside = Object.assign({}, window.dash_clientside, {
    analysisFeedback: {
        start: function (clicks, activeCell) {
            const dash = window.dash_clientside;
            if (dash.callback_context.triggered_id !== "update-shap-button") {
                dash.set_props("update-toast", {is_open: false});
                dash.set_props("update-shap-button", {disabled: false});
                return null;
            }
            if (!clicks || !activeCell) return dash.no_update;
            dash.set_props("update-shap-button", {disabled: true});
            dash.set_props("update-toast", {
                header: "Updating analysis", children: "Computing mortality risk, trajectories and SHAP…",
                className: "analysis-busy", duration: null, dismissable: false, is_open: true
            });
            return clicks;
        },

        finish: function (rejection, mortality, trajectories, shap, revision) {
            const dash = window.dash_clientside;
            if (!revision) return dash.no_update;
            if (rejection && rejection.revision === revision) {
                dash.set_props("update-toast", {is_open: false});
                return false;
            }
            const results = [mortality, trajectories, shap];
            const failed = results.some(r => r && r.revision === revision && r.failed);
            if (!failed && !results.every(r => r && r.revision === revision)) return dash.no_update;
            dash.set_props("update-toast", {
                header: failed ? "Update incomplete" : "Results ready",
                children: failed ? "Please reopen Edit Features and try again." :
                    "Mortality risk, trajectories and SHAP have been updated.",
                className: "", duration: failed ? null : 4000, dismissable: true, is_open: true
            });
            return false;
        }
    }
});
